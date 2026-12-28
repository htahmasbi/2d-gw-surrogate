# Guide: reproducing the baseline numbers and understanding the model

This walks through how the numbers in the README are obtained, what goes into the model, and how to extend it.
Read the files in the order given below; each is 50-200 lines.

## 1. Setup

```bash
cd 2d-gw-surrogate
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install -r requirements-optional.txt   # matminer, for the Magpie features (optional but recommended)
pip install matplotlib                     # only for scripts/learning_curve.py --plot
python -m pytest                           # should print "N passed"
```

## 2. The data layer: `src/gw2d/data.py`

`build_dataset(data_dir)` returns one dataframe with one row per completed calculation:

- reads `data/all_2el.csv` and `data/all_3el.csv` (parsed GW results) and merges `extra_*.csv` (analytic-continuation
  flags) and `struct_features.csv` (polarity, thickness);
- `status == "ok"` + `physics_ok` + a finite gap defines "usable"; separate `usable_soc_gap` / `usable_edges` /
  `usable_soc_edges` masks exist because SOC and edge values can be missing or flagged unreliable independently;
- a structure that failed and was later resubmitted (same `mc2d_id`, two rows) is deduplicated, keeping the
  successful run;
- adds `d10` (compound contains Zn/Cd/Hg/Cu/Ag/Au/Ga/In/Tl: these G0W0 labels are known to be underestimated, see the
  paper), `family` (anion-based chemistry group), `chemsys` (sorted element set) and `nelements`.

Try it:

```python
import sys; sys.path.insert(0, "src")
from gw2d.data import build_dataset
df, structs = build_dataset("data")
print(len(df), df.usable_soc_gap.sum(), df.family.value_counts())
```

## 3. Splits: `src/gw2d/splits.py`

The central rule: **rows of the same formula (polymorphs) must never be split between train and test**, or the
model "cheats" by seeing a near-duplicate of the test row during training. `group_kfold` / `group_random_split`
enforce this; `grouped_repeated_kfold` repeats it with different seeds so you get several independent estimates of
the test error instead of one.

`tests/test_splits.py` is the executable version of this rule: it builds a toy frame with polymorphs and asserts
no group appears on both sides, for every split function.

## 4. Baselines: `src/gw2d/baselines.py`

Three classes, same `fit(df, y)` / `predict(df)` interface:

- `IdentityBaseline(col)`: predicts `df[col]` unchanged (G0W0 = PBE). This is "no model", the number every other
  model must beat.
- `LinearBaseline(col, family=..., family_slope=...)`: ordinary least squares on the PBE gap, optionally with a
  per-anion-family intercept (and slope). This is the real baseline to beat, not zero: it already captures most of
  the PBE -> GW relation.
- `DeltaModel`: wraps any sklearn-style regressor to predict `y - df[base_col]` instead of `y` (delta/Δ-learning),
  then adds the baseline back at prediction time. All the gradient-boosting ("hgb") models use this.

`tests/test_baselines.py` builds a synthetic linear-plus-family-offset data set and checks that `LinearBaseline`
recovers the exact relation (MAE < 1e-8) while the plain linear model does not — a sanity check that the baseline
implementation is correct, independent of the real (noisy) GW data.

## 5. Features: `src/gw2d/featurize.py` and `src/gw2d/magpie.py`

Three feature families exist:

- `composition_features`: a small hand-written table of 6 elemental properties -> 38 statistics (mean/min/max/
  range/std/weighted-mean). Known to have errors (e.g. zero electronegativity for noble gases); kept for
  comparison/history.
- `structure_features`: 11 numbers from the pymatgen `Structure` (lattice, volume, area, thickness, density).
  Adds very little on top of composition (see the README table) — the 2D cells are dominated by ~20 A of vacuum,
  so these numbers barely vary.
- `magpie_features` (`magpie.py`, needs `matminer`): 132 Magpie statistics (Ward et al. 2016) of 22 elemental
  properties. Currently the best composition descriptor we have; cached with `lru_cache` since polymorphs repeat
  formulas.

`src/gw2d/registry.py.make_models(df, structs, pbe)` builds the feature matrices once and returns a dict of model
factories (`"hgb delta(...)"`, `"linear(...)"`, ...) used by every script below. Add a new model by adding one entry
here.

## 6. Evaluation: `src/gw2d/evaluate.py`

- `cross_validate`: repeated grouped CV, returns one row of out-of-fold predictions per repeat.
- `summarize_cv`: turns those predictions into MAE/RMSE/R2/bias, **mean and std over the repeats**, plus a
  **bootstrap 95% interval** of the MAE (resampling whole formulas, so the interval respects the grouping too).
  Always report the interval, not just the mean: with ~800 rows a single CV split is noisy.
- `learning_curve`: re-trains on growing random subsets of the *training groups* of each fold (same test fold at
  every size) to see whether more data would help.
- `holdout_predict`: a plain train/test split (used for the "hard" splits below, where train and test are
  chemically different, not random).

## 7. Reproducing the README tables

```bash
# in-distribution, all models, with bootstrap CIs and d10/binary/ternary subsets
python scripts/baselines.py --target gap-soc
python scripts/baselines.py --target gap-soc --exclude-d10   # drop the known-biased d10 labels

# extrapolation: grouped-by-chemical-system CV, binary<->ternary, leave-one-family-out
python scripts/hard_splits.py --target gap-soc

# does more data help? (saturating vs. still-improving models)
python scripts/learning_curve.py --target gap-soc --plot runs/lc.png --out runs/lc.json
```

`runs/` is gitignored; keep the JSON outputs locally or attach them to an issue/PR when comparing models.

## 8. How to add a new model or feature set

1. Write a feature function `my_feat(formula_or_row) -> np.ndarray` (see `magpie.py` for the pattern: cache it,
   return a fixed-length vector, never return NaN/inf).
2. Precompute the matrix once in `make_models` (`registry.py`) and close over it in a `DeltaModel` factory, exactly
   like the `magpie` entries.
3. Run `scripts/baselines.py` and, more importantly, `scripts/hard_splits.py` — a feature set that only improves the
   random/grouped-by-formula CV number but not binary->ternary or leave-one-family-out is probably just memorising
   chemistry, not learning something transferable (this is what happened with `composition+structure`, and what
   Magpie partially fixed).
4. Add a one-line result to the README table and a `TODO(...)` for what you'd try next.

## 9. What "good enough" looks like

The basis-set error of the labels themselves is of order 0.1 eV (see the paper's convergence tests), so a model MAE
much below that is not meaningful with the current data. The honest target is the **extrapolation** number
(binary -> ternary, leave-one-family-out), not the in-distribution CV number, because the real use case is
predicting gaps for *new* chemistries, not re-predicting ones already in the training set.
