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
