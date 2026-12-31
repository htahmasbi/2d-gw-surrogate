# 2D GW Surrogate

Surrogate models for $G_0W_0$ (and $G_0W_0$+SOC) quasiparticle band gaps and vacuum-aligned band edges of 2D monolayers, trained on CP2K/AiiDA high-throughput GW data (MC2D).

## Data (current snapshot)
- `data/all_2el.csv`, `data/all_3el.csv`: parsed GW results (gaps, SOC gaps, VBM/CBM, reliability flags, `structure_uuid`/`mc2d_id`).
- `data/struct_features.csv`: simple structural features (polar, thickness, c, area) keyed by `pk`.
- `data/structures.jsonl`: one pymatgen `Structure` dict per material (878, keyed by `structure_uuid`/`mc2d_id`).
- `data/c2db_g0w0.csv`: C2DB reference gaps/edges for comparison.
- `data/runreport*.csv`, `data/fail_reasons_3el.csv`, `data/manifest_3el.csv`: run provenance/failures.

Usable labels: 831 (status ok & physics_ok & finite gap). 238 contain a d$^{10}$ cation (Zn,Cd,Hg,Cu,Ag,Au,Ga,In,Tl). Edges masked by `g0w0_*_edges_reliable`.

## Plan
- Delta-learning targets: `G0W0(-SOC) - PBE` for gap, VBM, CBM (enforce `CBM-VBM=gap`).
- Structure GNN (e.g. ALIGNN / equivariant backbone; optional fine-tune of a UIP encoder) vs baselines (linear PBE->GW, composition model).
- Splits: random, element/chemistry holdout, binary->ternary extrapolation; stratify d10 vs non-d10.
- Rerun d10 cations with improved semicore PPs/basis; active-learning loop to scale to 10k-20k.

## Provenance
Source calculations: AiiDA+CP2K workflow (`aiida-gw`, MC2D pbe-v1). This repo holds only exported labels/structures (no AiiDA DB, no secrets).

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# gap only (SOC), delta-learning, random split
python scripts/train.py --targets gap-soc

# gap + VBM + CBM (SOC), delta-learning
python scripts/train.py --targets gap+edges-soc

# extrapolation test: train on binary, test on ternary
python scripts/train.py --targets gap+edges-soc --split binary-to-ternary

# 5-fold CV by formula
python scripts/train.py --targets gap+edges-soc --split cv --folds 5

# no delta (predict absolute values)
python scripts/train.py --targets gap+edges-soc --no-delta
```

Targets/presets: `gap`, `gap-soc`, `edges`, `edges-soc`, `gap+edges`, `gap+edges-soc` (or explicit names like `g0w0_soc_gap g0w0_soc_vbm`). Edge rows are masked by reliability flags.

## Baselines and evaluation (start here)

Every model is judged against simple baselines under **repeated grouped cross-validation** (rows of the same formula,
or chemical system with `--group-col chemsys`, are never split between train and test; the seed changes the folds):

```bash
python scripts/baselines.py --target gap-soc                 # all data
python scripts/baselines.py --target gap-soc --exclude-d10   # without the known-underestimated d10 labels
python -m pytest                                             # tests (no leakage, baselines, helpers)
```

Current numbers (G0W0+SOC gap, 831 labels, 5x5 grouped CV on formula, MAE in eV; from `scripts/baselines.py`):

| model | MAE |
|---|---|
| G0W0 = PBE+SOC | 2.07 |
| linear on PBE+SOC | 0.51 |
| linear on PBE+SOC + anion family | 0.48 |
| HGB (delta to PBE+SOC), PBE only | 0.53 |
| HGB, PBE + composition | 0.37 |
| HGB, PBE + composition + structure | 0.35 |
| HGB, PBE + Magpie (132 composition features) | 0.34 |
| HGB, PBE + Magpie + structure | 0.32 |

The structure features (lattice parameters, density, thickness) add little; the PBE gap is the dominant input.

### Magpie composition features (`src/gw2d/magpie.py`, optional: `pip install -r requirements-optional.txt`)

[Magpie](https://doi.org/10.1038/npjcompumats.2016.28) (132 statistics of 22 elemental properties, via `matminer`)
replaces the hand-written element table in `featurize.py` and **is the first change so far that improves
extrapolation, not only in-distribution CV** (MAE in eV):

| split | composition+structure (old) | Magpie+structure |
|---|---|---|
| grouped CV by formula | 0.35 | 0.32 |
| train binary -> test ternary | 0.52 | **0.46** (bias +0.12 -> +0.02) |
| train ternary -> test binary | 0.39 | 0.38 |

Binary -> ternary is the first split where a tabular model (0.46) beats the linear-with-family baseline (0.51); the
bias nearly vanishes.

`scripts/train.py` (the older multi-target gap+edges script) also accepts `--features magpie` / `magpie+structure`:

```bash
python scripts/train.py --targets gap-soc --features magpie+structure --split cv --folds 5
python scripts/train.py --targets gap+edges-soc --features magpie+structure --split cv --folds 5   # gap + VBM + CBM together
```

`scripts/baselines.py` / `scripts/hard_splits.py` / `scripts/learning_curve.py` (single-target, with bootstrap CIs
and the hard splits) pick up the Magpie models automatically when `matminer` is installed.


### Extrapolation and data size (`scripts/hard_splits.py`, `scripts/learning_curve.py`)

MAE in eV, G0W0+SOC gap, all 831 labels (the numbers without the d10 compounds are within 0.01-0.03 eV of these):

| split | linear PBE+SOC | linear + family | HGB PBE+comp | HGB + structure |
|---|---|---|---|---|
| grouped CV by formula | 0.51 | 0.48 | 0.37 | 0.35 |
| grouped CV by chemical system | 0.51 | 0.48 | 0.37 | 0.34 |
| train binary -> test ternary | 0.53 | 0.51 | 0.57 | 0.52 |
| train ternary -> test binary | 0.51 | 0.43 | 0.40 | 0.39 |

- Inside the training distribution the tabular model beats the linear fit by ~0.13 eV, but **from binary to ternary it
  does not beat the linear model with a family offset**: what it learns is mostly chemistry-specific.
- Leaving out a whole anion family costs 0.1-0.3 eV for the tabular models (fluorides are hardest, 0.63).
- Learning curves (5-fold grouped CV): the linear models are saturated; the tabular models are **not**
  (log-log slope -0.12 to -0.18 over the last three sizes). A naive power-law extrapolation of that slope from
  665 to 10 000 training rows would give MAE ~0.22 eV; treat this as an order of magnitude, not a prediction (label noise
  of ~0.1 eV from the basis set sets a floor).

The roadmap is in the docstring of `src/gw2d/__init__.py`; individual items are `TODO(...)` comments in the code. See `docs/GUIDE.md` for a step-by-step walkthrough of how to reproduce every number above.

Current baseline: sklearn (ridge/HGB) on composition+structure+SCF features. The data/split/target layer is model-agnostic so a GNN (e.g. ALIGNN/Equiformer/MACE readout) can be plugged in on top of `structures.jsonl`.
