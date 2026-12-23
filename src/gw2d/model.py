# TODO(model): GNN. Plan: (1) CGCNN and ALIGNN from scratch as references; (2) fine-tune a pretrained universal
#   potential (MACE-MP-0, CHGNet, MatterSim) as encoder with a delta-to-PBE head; (3) treat the ~20 A vacuum
#   correctly (periodic images, cutoff). Expect no gain over the tabular model at ~830 rows: re-evaluate at 10-20k.
# TODO(model): uncertainty for active learning: deep ensembles or MC-dropout for the GNN, quantile/NGBoost or
#   conformal prediction (MAPIE) for the tabular models, a Gaussian process on a low-dimensional input.
# TODO(model): classifiers for "will this calculation fail / have no gap / need a large-memory node" to avoid
#   spending core-hours on bad candidates (the 31 failures and 16 non-gapped runs are labelled in data/).
# TODO(model): hyper-parameter search with nested CV (optuna); the HGB settings below are fixed by hand.
# TODO(model): multi-task learning of gap + edges with a shared encoder.
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_model(kind="hgb", random_state=0):
    if kind == "hgb":
        base = HistGradientBoostingRegressor(
            max_depth=4,
            learning_rate=0.05,
            max_iter=500,
            min_samples_leaf=10,
            l2_regularization=1e-3,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=random_state,
        )
        # MultiOutputRegressor gives one model per target (needed for independent masks later)
        return MultiOutputRegressor(base)
    elif kind == "ridge":
        from sklearn.linear_model import Ridge

        return Pipeline([("scaler", StandardScaler()), ("model", MultiOutputRegressor(Ridge(alpha=1.0)))])
    else:
        raise ValueError(f"unknown model kind: {kind}")


def make_single_model(kind="hgb", random_state=0):
    if kind == "hgb":
        return HistGradientBoostingRegressor(
            max_depth=4,
            learning_rate=0.05,
            max_iter=500,
            min_samples_leaf=10,
            l2_regularization=1e-3,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=random_state,
        )
    elif kind == "ridge":
        from sklearn.linear_model import Ridge
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
    else:
        raise ValueError(f"unknown model kind: {kind}")


def fit_predict_per_target(X_train, Y_train, X_test, masks_train, model_kind="hgb", random_state=0):
    """Train one regressor per target, respecting per-target train masks.
    Y_*: (n, T) with nan where missing. masks_*: (n, T) bool."""
    n_test = X_test.shape[0]
    T = Y_train.shape[1]
    preds = np.full((n_test, T), np.nan)
    models = []
    for t in range(T):
        m = masks_train[:, t]
        if m.sum() < 5:
            # too few samples: predict train mean
            mean = float(np.nanmean(Y_train[m, t])) if m.sum() else 0.0
            preds[:, t] = mean
            models.append(("mean", mean))
            continue
        model = make_single_model(model_kind, random_state=random_state)
        model.fit(X_train[m], Y_train[m, t])
        preds[:, t] = model.predict(X_test)
        models.append(model)
    return preds, models
