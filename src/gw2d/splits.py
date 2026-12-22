import numpy as np
from sklearn.model_selection import GroupKFold, KFold


def random_split(df, seed=0, test_size=0.2):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    n_test = max(1, int(round(len(df) * test_size)))
    test = np.zeros(len(df), dtype=bool)
    test[idx[:n_test]] = True
    return ~test, test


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
    # yields (train_mask, test_mask)
    groups = df[group_col].astype(str).to_numpy()
    # GroupKFold is deterministic; shuffle via permuting groups
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    remap = {g: i for i, g in enumerate(uniq)}
    gidx = np.array([remap[g] for g in groups])
    n_splits = min(n_splits, len(uniq))
    splitter = GroupKFold(n_splits=n_splits)
    for tr, te in splitter.split(np.zeros(len(df)), groups=gidx):
        trm = np.zeros(len(df), dtype=bool)
        tem = np.zeros(len(df), dtype=bool)
        trm[tr] = True
        tem[te] = True
        yield trm, tem
