"""Reference models. Every learned model must be compared with these.

The G0W0 gap is a strong function of the PBE gap (G0W0 ~ 1.6*PBE + 0.5 eV, residual ~0.7 eV for the paper data), so
the question for any surrogate is how much it improves on the linear PBE -> GW relation, not on zero.

Each baseline has the interface  fit(df_train, y_train)  /  predict(df_test) -> array.

TODO(baselines): add a Gaussian-process / kernel ridge model on (PBE gap, anion family, mean electronegativity) as a
  second strong low-dimensional baseline (it also gives an uncertainty for free).
TODO(baselines): add a baseline that uses the C2DB G0W0 gap as input for the ~56 overlapping structures (transfer test).
TODO(baselines): edge targets (VBM/CBM vs vacuum): baseline = PBE edges + constant shift per anion family.
"""
import numpy as np
from sklearn.linear_model import LinearRegression

from .data import FAMILIES


class IdentityBaseline:
    """G0W0 = PBE (no correction). `col` is the PBE column ('scf_gap' or 'scf_soc_gap')."""

    def __init__(self, col):
        self.col = col
        self.name = f"identity({col})"

    def fit(self, df, y):
        return self

    def predict(self, df):
        return df[self.col].to_numpy(dtype=float)


class LinearBaseline:
    """Ordinary least squares on the PBE gap, optionally with one-hot anion-family offsets
    and a family-dependent slope."""

    def __init__(self, col, family=False, family_slope=False):
        self.col = col
        self.family = family
        self.family_slope = family_slope
        self.name = f"linear({col}" + ("+family" if family else "") + ("+slope" if family_slope else "") + ")"

    def _design(self, df):
        x = df[self.col].to_numpy(dtype=float)[:, None]
        cols = [x]
        if self.family:
            onehot = np.stack([(df["family"].to_numpy() == f).astype(float) for f in FAMILIES], axis=1)
            cols.append(onehot)
            if self.family_slope:
                cols.append(onehot * x)
        return np.hstack(cols)

    def fit(self, df, y):
        # ridge-free OLS; a family without training rows simply gets a zero column
        self.model = LinearRegression().fit(self._design(df), y)
        return self

    def predict(self, df):
        return self.model.predict(self._design(df))


class DeltaModel:
    """Wrap a feature-based regressor so that it learns  y - PBE  (delta learning).

    `make_regressor()` returns a fresh sklearn-style regressor; `features(df)` returns the feature matrix for the rows
    of `df` (the frame must keep the original index so that cached features can be looked up).
    """

    def __init__(self, name, make_regressor, features, base_col):
        self.name = name
        self.make_regressor = make_regressor
        self.features = features
        self.base_col = base_col

    def fit(self, df, y):
        self.reg = self.make_regressor()
        self.reg.fit(self.features(df), y - df[self.base_col].to_numpy(dtype=float))
        return self

    def predict(self, df):
        return self.reg.predict(self.features(df)) + df[self.base_col].to_numpy(dtype=float)
