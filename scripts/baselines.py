#!/usr/bin/env python3
"""Baselines and the current tabular model under repeated grouped cross-validation.

    python scripts/baselines.py --target gap-soc
    python scripts/baselines.py --target gap-soc --exclude-d10 --n-repeats 10 --out runs/baselines_gap_soc.json

Reports MAE (mean +- std over repeats, bootstrap CI), RMSE, R2 and bias for the whole set and for the subsets
d10 / non-d10 and binary / ternary.

TODO(scripts): replace this argparse script by a `gw2d` console command (typer/click) with sub-commands
  `gw2d baselines`, `gw2d train`, `gw2d evaluate`, and read the settings from a config file (pydantic/Hydra);
  configs/default.json is currently not used by any script.
TODO(scripts): log every run (config, git hash, data version, metrics) to MLflow or Weights & Biases.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from gw2d.baselines import DeltaModel, IdentityBaseline, LinearBaseline  # noqa: E402
from gw2d.data import build_dataset  # noqa: E402
from gw2d.evaluate import cross_validate, format_table, summarize_cv  # noqa: E402
from gw2d.featurize import composition_features, featurize_row  # noqa: E402

TARGETS = {  # name -> (label column, mask column, PBE column used as baseline / input)
    "gap": ("g0w0_gap", "usable_gap", "scf_gap"),
    "gap-soc": ("g0w0_soc_gap", "usable_soc_gap", "scf_soc_gap"),
}


def hgb():
    return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=500, min_samples_leaf=10,
                                         l2_regularization=1e-3, early_stopping=True, validation_fraction=0.15,
                                         random_state=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--target", default="gap-soc", choices=list(TARGETS))
    ap.add_argument("--exclude-d10", action="store_true", help="drop compounds with a d10 cation (known-underestimated labels)")
    ap.add_argument("--group-col", default="formula", choices=["formula", "chemsys"],
                    help="rows of the same group are never split between train and test")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="optional JSON output")
    args = ap.parse_args()

    label, mask, pbe = TARGETS[args.target]
    df, structs = build_dataset(args.data_dir)
    df = df[df[mask]].copy()
    if args.exclude_d10:
        df = df[~df["d10"]]
    df = df.reset_index(drop=True)
    y = df[label].to_numpy(dtype=float)
    groups = df[args.group_col].astype(str).to_numpy()
    print(f"target={label} rows={len(df)} groups({args.group_col})={len(set(groups))} d10={int(df.d10.sum())} "
          f"ternary={int((df.nelements >= 3).sum())} cv={args.n_splits}x{args.n_repeats}")

    # cached feature matrices (rows are looked up by the frame index)
    comp = np.vstack([composition_features(f) for f in df.formula])
    full = np.vstack([featurize_row(r, structs.get(r["structure_uuid"]))[0] for _, r in df.iterrows()])
    pbe_col = df[pbe].to_numpy(dtype=float)[:, None]
    X_pbe_comp = np.hstack([pbe_col, comp])

    models = {
        f"identity({pbe})": lambda: IdentityBaseline(pbe),
        f"linear({pbe})": lambda: LinearBaseline(pbe),
        f"linear({pbe}+family)": lambda: LinearBaseline(pbe, family=True),
        f"linear({pbe}+family+slope)": lambda: LinearBaseline(pbe, family=True, family_slope=True),
        f"hgb delta({pbe} only)": lambda: DeltaModel("hgb-pbe", hgb, lambda d: pbe_col[d.index], pbe),
        f"hgb delta({pbe}+composition)": lambda: DeltaModel("hgb-comp", hgb, lambda d: X_pbe_comp[d.index], pbe),
        f"hgb delta({pbe}+comp+structure)": lambda: DeltaModel("hgb-full", hgb, lambda d: full[d.index], pbe),
    }
    subsets = {"d10": df["d10"].to_numpy(), "non-d10": ~df["d10"].to_numpy(),
               "binary": (df["nelements"] == 2).to_numpy(), "ternary": (df["nelements"] >= 3).to_numpy()}
    results = {}
    for name, factory in models.items():
        preds = cross_validate(factory, df, y, args.group_col, args.n_splits, args.n_repeats, args.seed)
        results[name] = summarize_cv(preds, y, groups, subsets, n_boot=args.n_boot, seed=args.seed)

    for subset in ["all"] + list(subsets):
        if (subset in ("d10", "non-d10") and args.exclude_d10 and subset == "d10"):
            continue
        print(f"\n== {subset}")
        print(format_table(results, subset))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"config": vars(args), "n": len(df), "results": results}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
