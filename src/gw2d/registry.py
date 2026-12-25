"""Model registry: the named models used by the scripts, built on cached feature matrices.

Rows are looked up by the index of the frame, so the frame passed to `make_models` must keep a unique 0..n-1 index
(`df.reset_index(drop=True)`), and the slices that cross-validation passes to fit/predict keep that index.

TODO(registry): register the GNN models here once they exist, with the same fit(df, y) / predict(df) interface
  (the graph can be built from structures.jsonl and cached on disk).
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .baselines import DeltaModel, IdentityBaseline, LinearBaseline
from .featurize import composition_features, featurize_row


def hgb():
    return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=500, min_samples_leaf=10,
                                         l2_regularization=1e-3, early_stopping=True, validation_fraction=0.15,
                                         random_state=0)


def make_models(df, structs, pbe):
    comp = np.vstack([composition_features(f) for f in df.formula])
    full = np.vstack([featurize_row(r, structs.get(r["structure_uuid"]))[0] for _, r in df.iterrows()])
    pbe_col = df[pbe].to_numpy(dtype=float)[:, None]
    x_comp = np.hstack([pbe_col, comp])
    return {
        f"identity({pbe})": lambda: IdentityBaseline(pbe),
        f"linear({pbe})": lambda: LinearBaseline(pbe),
        f"linear({pbe}+family)": lambda: LinearBaseline(pbe, family=True),
        f"linear({pbe}+family+slope)": lambda: LinearBaseline(pbe, family=True, family_slope=True),
        f"hgb delta({pbe} only)": lambda: DeltaModel("hgb-pbe", hgb, lambda d: pbe_col[d.index], pbe),
        f"hgb delta({pbe}+composition)": lambda: DeltaModel("hgb-comp", hgb, lambda d: x_comp[d.index], pbe),
        f"hgb delta({pbe}+comp+structure)": lambda: DeltaModel("hgb-full", hgb, lambda d: full[d.index], pbe),
    }
