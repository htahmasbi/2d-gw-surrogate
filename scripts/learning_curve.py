#!/usr/bin/env python3
"""Learning curves: MAE as a function of the number of training rows.

    python scripts/learning_curve.py --target gap-soc --exclude-d10 --out runs/learning_curve.json --plot runs/learning_curve.png

The curves show how much a larger data set helps each model. They are measured on 5-fold grouped CV; the test folds are
the same for every training size.

TODO(learning_curve): fit a power law MAE = a * n^-b + c to the curves for an extrapolation with uncertainty
  (only meaningful when the curves are clearly not saturated); compare the exponents of the tabular models and the GNN.
TODO(learning_curve): repeat on the new data set (v2 labels) and per subset (binary, ternary, d10).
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

from gw2d.data import build_dataset  # noqa: E402
from gw2d.evaluate import learning_curve  # noqa: E402
from gw2d.registry import make_models  # noqa: E402

TARGETS = {"gap": ("g0w0_gap", "usable_gap", "scf_gap"), "gap-soc": ("g0w0_soc_gap", "usable_soc_gap", "scf_soc_gap")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--target", default="gap-soc", choices=list(TARGETS))
    ap.add_argument("--exclude-d10", action="store_true")
    ap.add_argument("--group-col", default="formula", choices=["formula", "chemsys"])
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4, 0.7, 1.0])
    ap.add_argument("--out", default="")
    ap.add_argument("--plot", default="")
    args = ap.parse_args()

    label, mask, pbe = TARGETS[args.target]
    df, structs = build_dataset(args.data_dir)
    df = df[df[mask]]
    if args.exclude_d10:
        df = df[~df["d10"]]
    df = df.reset_index(drop=True)
    y = df[label].to_numpy(dtype=float)
    models = make_models(df, structs, pbe)
    keep = [f"linear({pbe})", f"linear({pbe}+family)", f"hgb delta({pbe}+composition)", f"hgb delta({pbe}+comp+structure)"]
    keep = [k for k in keep if k in models] + [k for k in (f"hgb delta({pbe}+magpie)", f"hgb delta({pbe}+magpie+structure)") if k in models]
    results = {}
    print(f"target={label} rows={len(df)} group={args.group_col} repeats={args.n_repeats}")
    for name in keep:
        results[name] = learning_curve(models[name], df, y, args.group_col, args.fractions, 5, args.n_repeats)
        print(f"\n{name}")
        for f, r in results[name].items():
            print(f"  fraction {f:5.2f}  n_train {r['n_train']:6.0f}  MAE {r['mae']:.3f} +- {r['mae_std']:.3f}")
        ns = [r["n_train"] for r in results[name].values()]
        ms = [r["mae"] for r in results[name].values()]
        slope = np.polyfit(np.log(ns[-3:]), np.log(ms[-3:]), 1)[0]
        print(f"  local log-log slope over the last three sizes: {slope:.2f}  (0 = saturated)")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"config": vars(args), "rows": len(df), "results": results}, indent=2))
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        for name, res in results.items():
            ns = [r["n_train"] for r in res.values()]
            ms = np.array([r["mae"] for r in res.values()])
            sd = np.array([r["mae_std"] for r in res.values()])
            ax.errorbar(ns, ms, yerr=sd, marker="o", ms=3, lw=1, capsize=2, label=name.replace(f"({pbe}", "(PBE").replace(" delta", ""))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("number of training rows"); ax.set_ylabel("MAE (eV)")
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=170)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
