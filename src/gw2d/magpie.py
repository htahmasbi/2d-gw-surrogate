"""Magpie composition features (Ward et al., npj Comput. Mater. 2016), via matminer.

132 statistics (min, max, range, mean, average deviation, mode) of 22 elemental properties (atomic number, Mendeleev
number, atomic weight, melting point, columns/rows of the periodic table, electronegativity, covalent radius,
valence-electron counts per shell, ionization energy, ...). This replaces the hand-written, error-prone element
table in `featurize.py` (TODO there) with a maintained, widely used featurizer.

`matminer` is an optional dependency (`pip install matminer`); import it lazily so the rest of the package works
without it.

TODO(magpie): matminer also has `ElementProperty.from_preset("deml")` / `"magpie"` ionic-character featurizers
  (e.g. `IonProperty`, `OxidationStates`) and the `CompositionToOxidComposition` ones; try them once Magpie itself
  has been compared against the current composition features.
TODO(magpie): the local-environment / structure featurizers in matminer.featurizers.structure (e.g.
  `CrystalNNFingerprint`, density features) are a separate, likely more informative, descriptor family (see the
  structure-feature TODO in featurize.py); try them next.
"""
from functools import lru_cache

import numpy as np
from pymatgen.core import Composition


@lru_cache(maxsize=1)
def _featurizer():
    from matminer.featurizers.composition import ElementProperty

    return ElementProperty.from_preset("magpie")


def magpie_feature_names():
    return _featurizer().feature_labels()


@lru_cache(maxsize=4096)
def _magpie_vec(formula):
    comp = Composition(formula)
    vec = np.array(_featurizer().featurize(comp), dtype=float)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def magpie_features(formula):
    """132 Magpie composition features for one formula (cached: repeated formulas, e.g. polymorphs, are fast)."""
    return _magpie_vec(formula).copy()


def magpie_matrix(formulas):
    return np.vstack([magpie_features(f) for f in formulas])
