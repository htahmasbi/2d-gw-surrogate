"""Repeated grouped cross-validation with uncertainty on the metrics.

With ~830 materials the difference between two models is often smaller than the noise of a single split, so every
number is reported as  mean +- std over repeated grouped CV  and with a bootstrap confidence interval over groups.

TODO(evaluate): paired comparison between two models (same folds): bootstrap of the MAE difference, so that
  "model A is better than B" comes with a p-value / interval.
TODO(evaluate): calibration of the predictive uncertainty (reliability diagram, coverage of the conformal intervals)
  once the models return uncertainties.
TODO(evaluate): learning curves (MAE vs. number of training rows); they tell how much the 10-20k data set can help.
TODO(evaluate): error analysis by family, by number of atoms, polar/non-polar, and for the compounds that C2DB also
  contains (external check).
"""
import numpy as np

from .metrics import summarize
from .splits import grouped_repeated_kfold


def _mae(err):
    return float(np.mean(np.abs(err)))


def cross_validate(model_factory, df, y, group_col="formula", n_splits=5, n_repeats=5, seed=0):
    """Out-of-fold predictions for every repeat.

    model_factory() returns a fresh model with fit(df_train, y_train) / predict(df_test).
    Returns an array (n_repeats, n) of out-of-fold predictions.
    """
    preds = np.full((n_repeats, len(df)), np.nan)
    for rep, _, tr, te in grouped_repeated_kfold(df, group_col, n_splits, n_repeats, seed):
        model = model_factory().fit(df[tr], y[tr])
        preds[rep, te] = model.predict(df[te])
    return preds


def bootstrap_ci(abs_err, groups, n_boot=1000, seed=0, level=0.95):
    """Percentile interval of the MAE, resampling whole groups (formulas) with replacement.

    abs_err: absolute out-of-fold error per row (already averaged over the CV repeats)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index[g] for g in pick])
        vals.append(float(np.mean(abs_err[idx])))
    lo, hi = np.percentile(vals, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def summarize_cv(preds, y, groups, masks=None, n_boot=1000, seed=0):
    """Metrics of repeated CV predictions.

    mae/rmse/r2: mean and std over the repeats (each repeat pools its out-of-fold predictions);
    ci: bootstrap interval (over groups) of the MAE averaged over the repeats.
    masks: optional dict name -> boolean array for subgroup metrics (e.g. d10, ternary).
    """
    out = {}
    subsets = {"all": np.ones(len(y), dtype=bool)}
    subsets.update(masks or {})
    for name, m in subsets.items():
        per_rep = [summarize(y[m], p[m], name=name) for p in preds]
        abs_err = np.nanmean(np.abs(preds - y), axis=0)[m]
        row = {"n": int(m.sum())}
        for key in ("mae", "rmse", "r2", "bias"):
            v = np.array([r[key] for r in per_rep])
            row[key] = float(v.mean())
            row[key + "_std"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        row["mae_ci"] = bootstrap_ci(abs_err, groups[m], n_boot=n_boot, seed=seed)
        out[name] = row
    return out


def format_table(results, subset="all"):
    lines = [f"{'model':42s} {'n':>5s} {'MAE':>7s} {'+-std':>7s} {'95% CI (MAE)':>16s} {'RMSE':>7s} {'R2':>7s} {'bias':>7s}"]
    lines.append("-" * len(lines[0]))
    for name, res in results.items():
        r = res[subset]
        lo, hi = r["mae_ci"]
        lines.append(f"{name:42s} {r['n']:5d} {r['mae']:7.3f} {r['mae_std']:7.3f} {f'[{lo:.3f}, {hi:.3f}]':>16s} "
                     f"{r['rmse']:7.3f} {r['r2']:7.3f} {r['bias']:+7.3f}")
    return "\n".join(lines)


def holdout_predict(model_factory, df, y, train_mask, test_mask):
    """Fit on train_mask, predict test_mask. Returns an array (1, n) with NaN outside the test rows
    (the shape expected by summarize_cv)."""
    preds = np.full((1, len(df)), np.nan)
    model = model_factory().fit(df[train_mask], y[train_mask])
    preds[0, test_mask] = model.predict(df[test_mask])
    return preds


def learning_curve(model_factory, df, y, group_col="formula", fractions=(0.1, 0.2, 0.4, 0.7, 1.0),
                   n_splits=5, n_repeats=5, seed=0):
    """MAE as a function of the number of training rows.

    For every repeat and fold the training groups are subsampled to a fraction of the groups; the test fold is
    unchanged, so all fractions are evaluated on the same test rows. Returns {fraction: dict(n_train, mae (per repeat))}.
    """
    from .splits import grouped_repeated_kfold

    groups = df[group_col].astype(str).to_numpy()
    out = {f: {"n_train": [], "abs_err": [[] for _ in range(n_repeats)]} for f in fractions}
    for rep, k, tr, te in grouped_repeated_kfold(df, group_col, n_splits, n_repeats, seed):
        rng = np.random.default_rng(seed * 1000 + rep * 50 + k)
        train_groups = np.unique(groups[tr])
        order = rng.permutation(train_groups)
        for f in fractions:
            keep = set(order[: max(2, int(round(f * len(order))))])
            sub = tr & np.array([g in keep for g in groups])
            model = model_factory().fit(df[sub], y[sub])
            out[f]["n_train"].append(int(sub.sum()))
            out[f]["abs_err"][rep].append(np.abs(model.predict(df[te]) - y[te]))
    result = {}
    for f, d in out.items():
        per_rep = [float(np.mean(np.concatenate(errs))) for errs in d["abs_err"]]
        result[f] = {"n_train": float(np.mean(d["n_train"])), "mae": float(np.mean(per_rep)),
                     "mae_std": float(np.std(per_rep, ddof=1)) if len(per_rep) > 1 else float("nan")}
    return result
