import numpy as np
import pandas as pd

from gw2d.splits import group_kfold, group_random_split, grouped_repeated_kfold


def _df():
    # 40 formulas, every other one has a polymorph (two rows)
    rows = []
    for i in range(40):
        rows += [{"formula": f"X{i}", "chemsys": f"A-{i % 7}"}] * (2 if i % 2 == 0 else 1)
    return pd.DataFrame(rows)


def test_no_group_in_both_train_and_test():
    df = _df()
    for tr, te in group_kfold(df, "formula", n_splits=5, seed=1):
        assert not set(df.formula[tr]) & set(df.formula[te])
        assert not (tr & te).any() and (tr | te).all()
    tr, te = group_random_split(df, "formula", seed=3)
    assert not set(df.formula[tr]) & set(df.formula[te])


def test_chemsys_grouping():
    df = _df()
    for tr, te in group_kfold(df, "chemsys", n_splits=4, seed=0):
        assert not set(df.chemsys[tr]) & set(df.chemsys[te])


def test_every_row_tested_once_per_repeat_and_seed_changes_folds():
    df = _df()
    folds = {}
    for rep, k, tr, te in grouped_repeated_kfold(df, "formula", 5, 3, seed=0):
        folds.setdefault(rep, np.zeros(len(df), dtype=int))
        folds[rep] += te.astype(int)
    for rep in folds:
        assert (folds[rep] == 1).all()
    a = [te for _, _, _, te in grouped_repeated_kfold(df, "formula", 5, 1, seed=0)]
    b = [te for _, _, _, te in grouped_repeated_kfold(df, "formula", 5, 1, seed=1)]
    assert any((x != y).any() for x, y in zip(a, b))  # the seed really changes the assignment
