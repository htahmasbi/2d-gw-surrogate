import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

D10 = {"Zn", "Cd", "Hg", "Cu", "Ag", "Au", "Ga", "In", "Tl"}


def _elements(formula):
    return re.findall(r"[A-Z][a-z]?", str(formula))


def has_d10(formula):
    return bool(set(_elements(formula)) & D10)


def load_structures(path):
    structs = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            structs[e["structure_uuid"]] = e
    return structs


def _pick(row, col, default=np.nan):
    v = row.get(col, default)
    return default if pd.isna(v) else v


def build_dataset(data_dir, require_structure=True):
    data_dir = Path(data_dir)
    a2 = pd.read_csv(data_dir / "all_2el.csv")
    a3 = pd.read_csv(data_dir / "all_3el.csv")
    a2["source"] = "2el"
    a3["source"] = "3el"
    df = pd.concat([a2, a3], ignore_index=True)

    extra = pd.concat(
        [pd.read_csv(data_dir / "extra_2el.csv"), pd.read_csv(data_dir / "extra_3el.csv")],
        ignore_index=True,
    )
    extra = extra.drop_duplicates("pk")
    extra = extra.rename(
        columns={
            "g0w0_edges_reliable2": "g0w0_edges_reliable_extra",
            "g0w0_soc_edges_reliable2": "g0w0_soc_edges_reliable_extra",
        }
    )
    df = df.merge(extra, on="pk", how="left", suffixes=("", "_ex"))

    sfeat = pd.read_csv(data_dir / "struct_features.csv").drop_duplicates("pk")
    df = df.merge(sfeat, on="pk", how="left", suffixes=("", "_sf"))

    structs = load_structures(data_dir / "structures.jsonl")
    df["has_structure"] = df["structure_uuid"].isin(structs)

    # usable gap labels
    df["usable_gap"] = (
        (df["status"] == "ok")
        & (df["physics_ok"] == True)  # noqa: E712
        & df["g0w0_gap"].notna()
        & df["scf_gap"].notna()
    )
    df["usable_soc_gap"] = df["usable_gap"] & df["g0w0_soc_gap"].notna()

    # edge reliability (prefer explicit flag; fall back to extra flag)
    for col, extra_col in [
        ("g0w0_edges_reliable", "g0w0_edges_reliable_extra"),
        ("g0w0_soc_edges_reliable", "g0w0_soc_edges_reliable_extra"),
    ]:
        if col not in df:
            df[col] = np.nan
        df[col] = df[col].where(df[col].notna(), df[extra_col])

    df["usable_edges"] = (
        df["usable_gap"]
        & df["g0w0_vbm"].notna()
        & df["g0w0_cbm"].notna()
        & (df["g0w0_edges_reliable"] == True)  # noqa: E712
    )
    df["usable_soc_edges"] = (
        df["usable_soc_gap"]
        & df["g0w0_soc_vbm"].notna()
        & df["g0w0_soc_cbm"].notna()
        & (df["g0w0_soc_edges_reliable"] == True)  # noqa: E712
    )

    df["d10"] = df["formula"].map(has_d10)
    df["elements"] = df["formula"].map(_elements)
    df["nelements"] = df["elements"].map(lambda x: len(set(x)))

    if require_structure:
        df = df[df["has_structure"]].copy()
    return df.reset_index(drop=True), structs
