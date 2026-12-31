#!/usr/bin/env python3
# TODO(train): this script predates scripts/baselines.py. Port the multi-target (gap + edges) path to the
#   repeated grouped CV of gw2d.evaluate, or delete the duplicate split/CV code here.
# TODO(train): save the trained models (joblib) with their feature list and the data version, and add `predict`
#   for a new structure (CIF/POSCAR): featurize -> PBE gap from a cheap DFT run or a PBE surrogate -> GW gap.
# TODO(train): a PBE surrogate (structure -> PBE gap) so that the final model does not need a DFT run at all.
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gw2d.data import build_dataset
from gw2d.featurize import featurize_row
from gw2d.metrics import format_report, summarize
from gw2d.model import fit_predict_per_target
from gw2d.splits import binary_to_ternary, element_holdout, group_kfold, random_split
from gw2d.targets import TARGETS, resolve_targets


def build_matrices(df, structs, target_names, mode="composition+structure", delta=False):
    feats = []
    names = None
    for _, row in df.iterrows():
        s = structs.get(row["structure_uuid"])
        v, n = featurize_row(row, s, mode=mode)
        feats.append(v)
        names = n
    X = np.vstack(feats)
    # targets
    Y = np.zeros((len(df), len(target_names)), dtype=float)
    M = np.zeros((len(df), len(target_names)), dtype=bool)
    baselines = np.zeros((len(df), len(target_names)), dtype=float)
    for j, t in enumerate(target_names):
        spec = TARGETS[t]
        col = spec["column"]
        mask_col = spec["mask"]
        base_col = spec.get("baseline")
        y = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        m = df[mask_col].fillna(False).to_numpy(dtype=bool) & np.isfinite(y)
        b = np.zeros(len(df), dtype=float)
        if base_col and base_col in df.columns:
            b = pd.to_numeric(df[base_col], errors="coerce").to_numpy(dtype=float)
            if delta:
                # require baseline too
                m = m & np.isfinite(b)
                y = y - b
        Y[:, j] = y
        M[:, j] = m
        baselines[:, j] = b
    return X, Y, M, baselines, names


def pick_split(df, args):
    if args.split == "random":
        return random_split(df, seed=args.seed, test_size=args.test_size)
    if args.split == "binary-to-ternary":
        return binary_to_ternary(df)
    if args.split == "element-holdout":
        els = [e.strip() for e in args.holdout_elements.split(",") if e.strip()]
        if not els:
            raise SystemExit("--holdout-elements required for element-holdout split")
        return element_holdout(df, els, seed=args.seed)
    raise SystemExit(f"unknown split: {args.split}")


def eval_split(df, X, Y, M, B, train_mask, test_mask, target_names, args):
    preds, _ = fit_predict_per_target(X[train_mask], Y[train_mask], X[test_mask], M[train_mask],
                                      model_kind=args.model, random_state=args.seed)
    rows = []
    for j, t in enumerate(target_names):
        y_true = Y[test_mask, j].copy()
        y_pred = preds[:, j].copy()
        m = M[test_mask, j]
        # undo delta
        if args.delta:
            b = B[test_mask, j]
            y_true = y_true + b
            y_pred = y_pred + b
        rows.append(summarize(y_true[m], y_pred[m], name=t))
        # d10 stratified
        d10 = df.loc[test_mask, "d10"].to_numpy(dtype=bool)
        rows.append(summarize(y_true[m & d10], y_pred[m & d10], name=f"{t} [d10]"))
        rows.append(summarize(y_true[m & ~d10], y_pred[m & ~d10], name=f"{t} [non-d10]"))
    # consistency check for gap+edges
    names = list(target_names)
    def get(name):
        if name not in names:
            return None, None, None
        j = names.index(name)
        yt = Y[test_mask, j].copy(); yp = preds[:, j].copy(); mm = M[test_mask, j].copy()
        if args.delta:
            yt = yt + B[test_mask, j]; yp = yp + B[test_mask, j]
        return yt, yp, mm
    # TODO(train): BUG - `incons` below is computed on the full test_mask-length arrays, not filtered by `m`, so a
    #   single unmasked (nan) row in pg/pv/pc makes mae/rmse nan even though m.sum() > 0 (reproduce: --targets
    #   gap+edges-soc --split cv, "edge-consistency" rows print nan regardless of --features). Filter pg/pv/pc by m
    #   before computing incons.
    for gap_name, vbm_name, cbm_name in [("g0w0_gap","g0w0_vbm","g0w0_cbm"), ("g0w0_soc_gap","g0w0_soc_vbm","g0w0_soc_cbm")]:
        yg, pg, mg = get(gap_name); yv, pv, mv = get(vbm_name); yc, pc, mc = get(cbm_name)
        if yg is None or yv is None or yc is None:
            continue
        m = mg & mv & mc
        if m.sum():
            incons = (pc - pv) - pg
            rows.append({"name": f"{gap_name} edge-consistency", "n": int(m.sum()),
                         "mae": float(np.mean(np.abs(incons))), "rmse": float(np.sqrt(np.mean(incons**2))),
                         "r2": float("nan"), "bias": float(np.mean(incons))})
    return rows, preds


def main():
    ap = argparse.ArgumentParser(description="Train/evaluate GW surrogate baselines.")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--targets", nargs="+", default=["gap+edges-soc"],
                    help="Preset or target names (e.g. gap-soc, gap+edges-soc, g0w0_vbm)")
    ap.add_argument("--delta", action="store_true", help="Delta-learning (predict target - PBE baseline)")
    ap.add_argument("--no-delta", dest="delta", action="store_false")
    ap.set_defaults(delta=True)
    ap.add_argument("--model", default="hgb", choices=["hgb", "ridge"])
    ap.add_argument("--features", default="composition+structure",
                    choices=["composition", "structure", "composition+structure", "magpie", "magpie+structure"])
    ap.add_argument("--split", default="random", choices=["random", "binary-to-ternary", "element-holdout", "cv"])
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--holdout-elements", default="", help="Comma-separated elements for element-holdout")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    target_names = resolve_targets(args.targets)
    df, structs = build_dataset(args.data_dir, require_structure=True)
    X, Y, M, B, feat_names = build_matrices(df, structs, target_names, mode=args.features, delta=args.delta)

    print(f"rows={len(df)} features={X.shape[1]} targets={target_names} delta={args.delta} split={args.split} model={args.model}")
    print(f"usable per target: " + ", ".join(f"{t}={int(M[:,j].sum())}" for j,t in enumerate(target_names)))

    all_rows = []
    if args.split == "cv":
        for k, (tr, te) in enumerate(group_kfold(df, group_col="formula", n_splits=args.folds, seed=args.seed)):
            rows, _ = eval_split(df, X, Y, M, B, tr, te, target_names, args)
            for r in rows:
                r["fold"] = k
            all_rows.extend(rows)
        # aggregate
        agg = []
        for tname in sorted(set(r["name"] for r in all_rows)):
            rs = [r for r in all_rows if r["name"] == tname and r.get("n", 0) > 0]
            if not rs:
                agg.append({"name": tname, "n": 0}); continue
            agg.append({"name": tname, "n": int(sum(r["n"] for r in rs)),
                        "mae": float(np.mean([r["mae"] for r in rs])),
                        "rmse": float(np.mean([r["rmse"] for r in rs])),
                        "r2": float(np.nanmean([r["r2"] for r in rs])),
                        "bias": float(np.mean([r["bias"] for r in rs]))})
        print(format_report(agg))
        report = {"config": vars(args), "targets": target_names, "n": len(df), "cv_folds": args.folds, "aggregate": agg}
    else:
        tr, te = pick_split(df, args)
        # intersect with rows that have any target
        has_any = M.any(axis=1)
        tr = tr & has_any
        te = te & has_any
        print(f"train={int(tr.sum())} test={int(te.sum())}")
        rows, _ = eval_split(df, X, Y, M, B, tr, te, target_names, args)
        print(format_report(rows))
        report = {"config": vars(args), "targets": target_names, "n": len(df),
                  "train": int(tr.sum()), "test": int(te.sum()), "results": rows}

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
