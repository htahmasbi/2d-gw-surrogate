"""Train/test splits.

All splits that are used for model comparison must keep chemically related rows together: polymorphs of one formula
(9% of the rows) are almost identical, so a random row split leaks information from train to test.

TODO(splits): add a prototype/structure-type split (group by space group + stoichiometry), a leave-one-anion-family-out
  split and a leave-one-cation-out split; these are the realistic extrapolation tests for the 10-20k data set.
TODO(splits): nested CV for hyper-parameter selection (the models currently use fixed hyper-parameters).
TODO(splits): time/campaign split once the new data set exists (train on the MC2D batches, test on the new structures).
"""
import numpy as np


def group_labels(df, group_col="formula"):
    return df[group_col].astype(str).to_numpy()


def group_random_split(df, group_col="formula", seed=0, test_size=0.2):
    """Random split in which all rows of a group (default: formula) are either in train or in test."""
    groups = group_labels(df, group_col)
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_test = max(1, int(round(len(uniq) * test_size)))
    test_groups = set(uniq[:n_test])
    test = np.array([g in test_groups for g in groups])
    return ~test, test


def random_split(df, seed=0, test_size=0.2, group_col="formula"):
    """Kept for the CLI; groups by formula by default (an ungrouped random split leaks polymorphs)."""
    return group_random_split(df, group_col=group_col, seed=seed, test_size=test_size)


def element_holdout(df, test_elements, seed=0):
    te = set(test_elements)
    is_test = df["elements"].map(lambda els: bool(set(els) & te)).to_numpy()
    if is_test.sum() == 0 or is_test.sum() == len(df):
        raise ValueError(f"element holdout produced empty split for {test_elements}")
    return ~is_test, is_test


def binary_to_ternary(df):
    # train on 2el, test on 3el (by actual element count)
    is_test = (df["nelements"] >= 3).to_numpy()
    is_train = (df["nelements"] == 2).to_numpy()
    return is_train, is_test


def group_kfold(df, group_col="formula", n_splits=5, seed=0):
    """Grouped k-fold with a seed-dependent assignment of the groups to the folds.

    (sklearn's GroupKFold is deterministic: the seed had almost no effect on the folds, which made repeated runs
    look more stable than they are.) Yields (train_mask, test_mask).
    """
    groups = group_labels(df, group_col)
    uniq = np.array(sorted(set(groups)))
    n_splits = min(n_splits, len(uniq))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in groups])
    for k in range(n_splits):
        test = fold == k
        yield ~test, test


def grouped_repeated_kfold(df, group_col="formula", n_splits=5, n_repeats=5, seed=0):
    """Repeated grouped k-fold. Yields (repeat, fold, train_mask, test_mask)."""
    for rep in range(n_repeats):
        for k, (tr, te) in enumerate(group_kfold(df, group_col=group_col, n_splits=n_splits, seed=seed + rep)):
            yield rep, k, tr, te
