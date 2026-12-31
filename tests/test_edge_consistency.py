"""Regression test for the edge-consistency NaN bug in scripts/train.py.

Mechanism: in `eval_split`, `pg/pv/pc = preds[:, j] + B[test_mask, j]` (delta-learning adds the PBE baseline back).
If a row's baseline is missing for one target (e.g. no PBE VBM value, so that row is excluded from that target's
own mask), `pg`/`pv`/`pc` is NaN *at that row* even though the row is correctly excluded from the intersected mask
`m = mg & mv & mc`. The buggy code computed `incons = (pc - pv) - pg` over the *full*, unfiltered arrays and only
used `m` to report the row count `n`, so one such row made every MAE/RMSE NaN even though `m.sum() > 0`. Fixed by
indexing `pg`/`pv`/`pc` with `m` before taking the difference.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train  # noqa: E402  (scripts/train.py)


def test_edge_consistency_ignores_rows_excluded_by_the_mask():
    n = 20
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"formula": [f"F{i}" for i in range(n)], "d10": np.zeros(n, dtype=bool)})
    target_names = ["g0w0_soc_gap", "g0w0_soc_vbm", "g0w0_soc_cbm"]
    X = rng.uniform(-1, 1, size=(n, 4))
    Y = rng.uniform(-5, 5, size=(n, 3))
    B = rng.uniform(-2, 2, size=(n, 3))  # PBE baselines, used because args.delta=True below
    M = np.ones((n, 3), dtype=bool)

    # row 5: the VBM baseline is missing (as happens for real structures without a usable PBE edge), so VBM is
    # excluded from the mask at that row; gap and CBM stay usable there (their own baselines are present).
    bad_row = 5
    B[bad_row, 1] = np.nan
    M[bad_row, 1] = False

    test_mask = np.ones(n, dtype=bool)
    args = SimpleNamespace(delta=True, model="ridge", seed=0)

    rows, preds = train.eval_split(df, X, Y, M, B, test_mask, test_mask, target_names, args)
    consistency = [r for r in rows if r["name"].endswith("edge-consistency")]
    assert consistency, "no edge-consistency row was produced"
    for row in consistency:
        assert row["n"] == n - 1, row  # bad_row correctly excluded from the reported count
        assert np.isfinite(row["mae"]), row  # must not be NaN just because row 5's VBM baseline was missing
        assert np.isfinite(row["rmse"]), row
        assert np.isfinite(row["bias"]), row
