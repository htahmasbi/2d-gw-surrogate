import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# TODO(data): the d10 labels (Zn, Cd, Hg, Cu, Ag, Au, Ga, In, Tl) are underestimated by ~0.8 eV on average with the
#   current CP2K setup (comparison with C2DB, see the paper). They are kept and flagged here; replace them with the
#   recomputed G0W0 / evGW0 labels (improved basis + pseudopotentials) and keep the old ones as dataset version v1.
D10 = {"Zn", "Cd", "Hg", "Cu", "Ag", "Au", "Ga", "In", "Tl"}

# anion order used in the paper to assign a family (first match wins; O before the halogens)
ANION_ORDER = ["F", "O", "Cl", "Br", "I", "S", "Se", "Te", "N", "P", "As", "Sb", "Bi", "C", "H", "B"]
FAMILY_OF = {"F": "fluoride", "Cl": "chloride", "Br": "bromide", "I": "iodide", "O": "oxide", "S": "sulfide",
             "Se": "selenide", "Te": "telluride", "N": "pnictide", "P": "pnictide", "As": "pnictide", "Sb": "pnictide",
             "Bi": "pnictide"}
FAMILIES = ["fluoride", "chloride", "bromide", "iodide", "oxide", "sulfide", "selenide", "telluride", "pnictide", "other"]


def anion_family(formula):
    els = set(_elements(formula))
    anion = next((a for a in ANION_ORDER if a in els), None)
    return FAMILY_OF.get(anion, "other")


def chemsys(formula):
    """Chemical system (sorted element set), e.g. 'Br-Cu'. Used to group compounds that share all elements."""
    return "-".join(sorted(set(_elements(formula))))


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
    df["family"] = df["formula"].map(anion_family)
    df["chemsys"] = df["formula"].map(chemsys)

    # a structure that failed and was resubmitted appears twice (e.g. mc2d-2142): keep the successful run
    df = df.sort_values("status", key=lambda s: (s != "ok")).drop_duplicates("mc2d_id", keep="first").sort_index()

    # TODO(data): a VBM above the vacuum level is unphysical (4 ternaries: MgAl2Se4, GeBi2Te4, Al2FeS4, SnBi2Se4); the
    #   gap labels of such compounds may be fine, but their edges are not. Also decide how to treat polar layers
    #   (vacuum level = average of both sides) and the 15 ternaries whose PBE gap differs from MC2D by > 0.25 eV.
    df["vbm_unphysical"] = df["g0w0_soc_vbm"] > 0
    df["usable_soc_edges"] = df["usable_soc_edges"] & ~df["vbm_unphysical"]

    if require_structure:
        df = df[df["has_structure"]].copy()
    return df.reset_index(drop=True), structs
