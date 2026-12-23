# TODO(metrics): add the median absolute error, the 90th percentile of |error| and the fraction of rows within
#   0.1 / 0.3 eV (the useful accuracy thresholds for screening), and a physically motivated error budget:
#   the basis-set error of the labels is ~0.1 eV, so a model MAE below that is not meaningful.
import numpy as np


def summarize(y_true, y_pred, name="target"):
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() == 0:
        return {"name": name, "n": 0}
    err = y_pred[m] - y_true[m]
    return {
        "name": name,
        "n": int(m.sum()),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": float(1 - np.sum(err**2) / np.sum((y_true[m] - y_true[m].mean()) ** 2)) if m.sum() > 1 else float("nan"),
        "bias": float(np.mean(err)),
    }


def format_report(rows):
    lines = []
    header = f"{'target':28s} {'n':>5s} {'MAE':>8s} {'RMSE':>8s} {'R2':>8s} {'bias':>8s}"
    lines.append(header)
    lines.append("-" * len(header))
    for r in rows:
        if r.get("n", 0) == 0:
            lines.append(f"{r['name']:28s} {'0':>5s}")
        else:
            lines.append(
                f"{r['name']:28s} {r['n']:5d} {r['mae']:8.4f} {r['rmse']:8.4f} {r['r2']:8.4f} {r['bias']:8.4f}"
            )
    return "\n".join(lines)
