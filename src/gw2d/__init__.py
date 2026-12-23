"""gw2d: surrogate models for G0W0 / evGW0 quasiparticle gaps and band edges of 2D materials.

Roadmap (details as TODO(...) comments next to the code they concern; grep for "TODO"):

 1. Data      - versioned label file with schema and checks; v1 = current CP2K G0W0 (d10 labels flagged), v2 = new basis /
                pseudopotentials + evGW0; loader from Zenodo/Materials Cloud instead of copying CSV files into git.
 2. Baselines - identity, linear PBE->GW (+ anion family) under repeated grouped CV (done: gw2d.baselines/evaluate);
                every model is judged against them.
 3. Features  - element data from pymatgen/matminer, local-environment and PBE-derived descriptors.
 4. Models    - tabular (HGB, GP) -> GNN (CGCNN, ALIGNN, fine-tuned MACE/CHGNet) with uncertainty.
 5. Splits    - prototype, anion-family and cation holdout, binary -> ternary, nested CV for hyper-parameters.
 6. Active learning - choose the next 10-20k structures by uncertainty and cost; failure/cost classifiers;
                estimate the core-hour budget (about 140 core-hours per run in the current data).
 7. Structures - source of 10-20k candidate monolayers (MC2D, C2DB, 2DMatPedia, substitution, generative models with
                MLIP pre-relaxation) and the filters of the paper (non-magnetic, closed shell, gap > 0.05 eV).
 8. Package   - pyproject entry points, typed config (pydantic/Hydra), experiment tracking, model cards, docs, CI.
 9. Paper     - comparison v1 vs v2 labels (basis, pseudopotential, evGW0), transfer to C2DB / experiment.
"""
