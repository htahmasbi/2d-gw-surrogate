#!/usr/bin/env python3
"""Out-of-distribution evaluation: how well do the models extrapolate?

    python scripts/hard_splits.py --target gap-soc
    python scripts/hard_splits.py --target gap-soc --exclude-d10

Splits: (1) grouped CV by chemical system (no shared element set between train and test), (2) binary -> ternary,
(3) ternary -> binary, (4) leave one anion family out (train on the others, test on the family).

TODO(hard_splits): leave-one-cation-out and leave-one-row/period-out splits; prototype (space group + stoichiometry)
  holdout; compounds that contain an element that never appears in the training set (rare-element test).
TODO(hard_splits): report these numbers per model in the paper/README with the same baselines.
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

from gw2d.data import FAMILIES, build_dataset  # noqa: E402
from gw2d.evaluate import cross_validate, holdout_predict, summarize_cv  # noqa: E402
from gw2d.registry import make_models  # noqa: E402

TARGETS = {"gap": ("g0w0_gap", "usable_gap", "scf_gap"), "gap-soc": ("g0w0_soc_gap", "usable_soc_gap", "scf_soc_gap")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--target", default="gap-soc", choices=list(TARGETS))
    ap.add_argument("--exclude-d10", action="store_true")
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--min-family", type=int, default=15, help="smallest family used for leave-one-family-out")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    label, mask, pbe = TARGETS[args.target]
    df, structs = build_dataset(args.data_dir)
    df = df[df[mask]]
    if args.exclude_d10:
        df = df[~df["d10"]]
    df = df.reset_index(drop=True)
    y = df[label].to_numpy(dtype=float)
    models = make_models(df, structs, pbe)
    keep = [k for k in models if not k.startswith("identity")]
    keep = [k for k in keep if "family+slope" not in k and "only" not in k]
    models = {k: models[k] for k in keep}
    print(f"target={label} rows={len(df)} d10={int(df.d10.sum())} ternary={int((df.nelements >= 3).sum())}")

    results = {}

    def run_holdout(title, train_mask, test_mask):
        res = {}
        for name, factory in models.items():
            preds = holdout_predict(factory, df, y, train_mask, test_mask)
            res[name] = summarize_cv(preds, y, df["formula"].to_numpy(), {"test": test_mask}, n_boot=500)["test"]
        results[title] = res
        print(f"\n== {title}  (train {int(train_mask.sum())}, test {int(test_mask.sum())})")
        print(f"{'model':42s} {'MAE':>7s} {'95% CI':>16s} {'RMSE':>7s} {'bias':>7s}")
        for name, r in res.items():
            lo, hi = r["mae_ci"]
            print(f"{name:42s} {r['mae']:7.3f} {f'[{lo:.3f}, {hi:.3f}]':>16s} {r['rmse']:7.3f} {r['bias']:+7.3f}")

    # (1) grouped CV by chemical system
    res = {}
    groups = df["chemsys"].to_numpy()
    for name, factory in models.items():
        preds = cross_validate(factory, df, y, "chemsys", 5, args.n_repeats)
        res[name] = summarize_cv(preds, y, groups, n_boot=500)["all"]
    results["grouped CV by chemical system"] = res
    print(f"\n== grouped CV by chemical system ({len(set(groups))} systems)")
    print(f"{'model':42s} {'MAE':>7s} {'+-std':>7s} {'95% CI':>16s} {'RMSE':>7s}")
    for name, r in res.items():
        lo, hi = r["mae_ci"]
        print(f"{name:42s} {r['mae']:7.3f} {r['mae_std']:7.3f} {f'[{lo:.3f}, {hi:.3f}]':>16s} {r['rmse']:7.3f}")

    binary = (df["nelements"] == 2).to_numpy()
    ternary = (df["nelements"] >= 3).to_numpy()
    run_holdout("train binary -> test ternary", binary, ternary)
    run_holdout("train ternary -> test binary", ternary, binary)

    fam = df["family"].to_numpy()
    for f in FAMILIES:
        n = int((fam == f).sum())
        if n >= args.min_family:
            run_holdout(f"leave out family: {f}", fam != f, fam == f)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"config": vars(args), "results": results}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
