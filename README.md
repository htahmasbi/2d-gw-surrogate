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

The structure features (lattice parameters, density, thickness) add little; the PBE gap is the dominant input.
The roadmap is in the docstring of `src/gw2d/__init__.py`; individual items are `TODO(...)` comments in the code.

Current baseline: sklearn (ridge/HGB) on composition+structure+SCF features. The data/split/target layer is model-agnostic so a GNN (e.g. ALIGNN/Equiformer/MACE readout) can be plugged in on top of `structures.jsonl`.
