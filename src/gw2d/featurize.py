import numpy as np
from pymatgen.core import Composition, Structure

try:
    from .magpie import magpie_feature_names, magpie_features
    HAVE_MAGPIE = True
except ImportError:  # matminer not installed (pip install -r requirements-optional.txt)
    HAVE_MAGPIE = False

# element properties (Z, group, period, X, atomic_mass, covalent_radius, row/col proxies)
# minimal built-in table to avoid extra deps; enough for a baseline.
#
# TODO(features): replace this hand-typed table (it has errors, e.g. electronegativity 0 for noble gases and rounded
#   values) by pymatgen/matminer element data, and add valence-electron counts, polarizability and ionic radii.
# TODO(features): the structure features below (lattice parameters, volume, density) carry almost no information
#   (CV MAE 0.345 with them vs 0.367 without); use local-environment descriptors instead: coordination numbers,
#   bond lengths, SOAP or a GNN embedding. The thickness must be wrap-aware (see struct_features.csv).
# TODO(features): PBE-derived descriptors that are already computed for every run and stored in AiiDA: orbital
#   (PDOS) character of the band edges, direct-vs-indirect gap, band widths, effective masses, dielectric
#   screening proxies (thickness, area per atom, ionic character).
# TODO(features): C2DB-style 2D screening descriptors (e.g. the QEH-model polarizability) as a physical input.
# fmt: (Z, group, period, electronegativity, atomic_mass, covalent_radius)
_ELEM = {
    "H": (1, 1, 1, 2.20, 1.008, 0.31), "He": (2, 18, 1, 0.0, 4.003, 0.28),
    "Li": (3, 1, 2, 0.98, 6.94, 1.28), "Be": (4, 2, 2, 1.57, 9.012, 0.96),
    "B": (5, 13, 2, 2.04, 10.81, 0.84), "C": (6, 14, 2, 2.55, 12.011, 0.76),
    "N": (7, 15, 2, 3.04, 14.007, 0.71), "O": (8, 16, 2, 3.44, 15.999, 0.66),
    "F": (9, 17, 2, 3.98, 18.998, 0.57), "Ne": (10, 18, 2, 0.0, 20.18, 0.58),
    "Na": (11, 1, 3, 0.93, 22.99, 1.66), "Mg": (12, 2, 3, 1.31, 24.305, 1.41),
    "Al": (13, 13, 3, 1.61, 26.982, 1.21), "Si": (14, 14, 3, 1.90, 28.085, 1.11),
    "P": (15, 15, 3, 2.19, 30.974, 1.07), "S": (16, 16, 3, 2.58, 32.06, 1.05),
    "Cl": (17, 17, 3, 3.16, 35.45, 1.02), "Ar": (18, 18, 3, 0.0, 39.948, 1.06),
    "K": (19, 1, 4, 0.82, 39.098, 2.03), "Ca": (20, 2, 4, 1.00, 40.078, 1.76),
    "Sc": (21, 3, 4, 1.36, 44.956, 1.70), "Ti": (22, 4, 4, 1.54, 47.867, 1.60),
    "V": (23, 5, 4, 1.63, 50.942, 1.53), "Cr": (24, 6, 4, 1.66, 51.996, 1.39),
    "Mn": (25, 7, 4, 1.55, 54.938, 1.39), "Fe": (26, 8, 4, 1.83, 55.845, 1.32),
    "Co": (27, 9, 4, 1.88, 58.933, 1.26), "Ni": (28, 10, 4, 1.91, 58.693, 1.24),
    "Cu": (29, 11, 4, 1.90, 63.546, 1.32), "Zn": (30, 12, 4, 1.65, 65.38, 1.22),
    "Ga": (31, 13, 4, 1.81, 69.723, 1.22), "Ge": (32, 14, 4, 2.01, 72.63, 1.20),
    "As": (33, 15, 4, 2.18, 74.922, 1.19), "Se": (34, 16, 4, 2.55, 78.971, 1.20),
    "Br": (35, 17, 4, 2.96, 79.904, 1.20), "Kr": (36, 18, 4, 3.0, 83.798, 1.16),
    "Rb": (37, 1, 5, 0.82, 85.468, 2.20), "Sr": (38, 2, 5, 0.95, 87.62, 1.95),
    "Y": (39, 3, 5, 1.22, 88.906, 1.90), "Zr": (40, 4, 5, 1.33, 91.224, 1.75),
    "Nb": (41, 5, 5, 1.6, 92.906, 1.64), "Mo": (42, 6, 5, 2.16, 95.95, 1.54),
    "Tc": (43, 7, 5, 1.9, 98.0, 1.47), "Ru": (44, 8, 5, 2.2, 101.07, 1.46),
    "Rh": (45, 9, 5, 2.28, 102.91, 1.42), "Pd": (46, 10, 5, 2.20, 106.42, 1.39),
    "Ag": (47, 11, 5, 1.93, 107.87, 1.45), "Cd": (48, 12, 5, 1.69, 112.41, 1.44),
    "In": (49, 13, 5, 1.78, 114.82, 1.42), "Sn": (50, 14, 5, 1.96, 118.71, 1.39),
    "Sb": (51, 15, 5, 2.05, 121.76, 1.39), "Te": (52, 16, 5, 2.1, 127.6, 1.38),
    "I": (53, 17, 5, 2.66, 126.9, 1.39), "Xe": (54, 18, 5, 2.6, 131.29, 1.40),
    "Cs": (55, 1, 6, 0.79, 132.91, 2.44), "Ba": (56, 2, 6, 0.89, 137.33, 2.15),
    "La": (57, 3, 6, 1.1, 138.91, 2.07), "Hf": (72, 4, 6, 1.3, 178.49, 1.75),
    "Ta": (73, 5, 6, 1.5, 180.95, 1.70), "W": (74, 6, 6, 2.36, 183.84, 1.62),
    "Re": (75, 7, 6, 1.9, 186.21, 1.51), "Os": (76, 8, 6, 2.2, 190.23, 1.44),
    "Ir": (77, 9, 6, 2.20, 192.22, 1.41), "Pt": (78, 10, 6, 2.28, 195.08, 1.36),
    "Au": (79, 11, 6, 2.54, 196.97, 1.36), "Hg": (80, 12, 6, 2.00, 200.59, 1.32),
    "Tl": (81, 13, 6, 1.62, 204.38, 1.45), "Pb": (82, 14, 6, 2.33, 207.2, 1.46),
    "Bi": (83, 15, 6, 2.02, 208.98, 1.48),
}


def _elt_vec(sym):
    return np.array(_ELEM.get(sym, (0, 0, 0, 0.0, 0.0, 0.0)), dtype=float)


def composition_features(formula):
    comp = Composition(formula)
    el_amt = [(str(el), float(amt)) for el, amt in comp.items()]
    total = sum(a for _, a in el_amt)
    fracs = np.array([a / total for _, a in el_amt], dtype=float)
    mats = np.stack([_elt_vec(el) for el, _ in el_amt], axis=0)  # (n,6)
    # stats: mean, min, max, range, std, frac-weighted mean
    mean = mats.mean(axis=0)
    vmin = mats.min(axis=0)
    vmax = mats.max(axis=0)
    vrange = vmax - vmin
    std = mats.std(axis=0)
    wmean = (fracs[:, None] * mats).sum(axis=0)
    nsites = total
    nelems = len(el_amt)
    return np.concatenate([[nsites, nelems], mean, vmin, vmax, vrange, std, wmean])


COMP_NAMES = (
    ["n_atoms_formula", "n_elements"]
    + [f"{s}_{p}" for s in ["mean", "min", "max", "range", "std", "wmean"] for p in ["Z", "group", "period", "X", "mass", "rcov"]]
)


def structure_features(struct_dict):
    s = Structure.from_dict(struct_dict)
    lat = s.lattice
    a, b, c = lat.abc
    alpha, beta, gamma = lat.angles
    vol = lat.volume
    # 2D-ish: thickness from z extent
    zs = np.array([site.coords[2] for site in s])
    thickness = float(zs.max() - zs.min())
    # in-plane cell area (2D)
    m = lat.matrix
    area = float(np.linalg.norm(np.cross(m[0], m[1])))
    density = len(s) / vol if vol > 0 else 0.0
    return np.array([a, b, c, alpha, beta, gamma, vol, area, thickness, density, len(s)], dtype=float)


STRUCT_NAMES = ["a", "b", "c", "alpha", "beta", "gamma", "volume", "area", "thickness", "density", "nsites"]


def featurize_row(row, struct_entry, mode="composition+structure"):
    """mode is a '+'-separated combination of: composition, magpie, structure.

    'composition' and 'magpie' are alternative composition descriptors (use one, not usually both); 'structure'
    can be added to either. Unrecognized mode tokens are silently ignored (e.g. "magpie" alone skips composition).
    """
    feats = []
    names = []
    if "composition" in mode:
        feats.append(composition_features(row["formula"]))
        names.extend(COMP_NAMES)
    if "magpie" in mode:
        if not HAVE_MAGPIE:
            raise ImportError("mode='%s' needs matminer: pip install -r requirements-optional.txt" % mode)
        feats.append(magpie_features(row["formula"]))
        names.extend(magpie_feature_names())
    if "structure" in mode and struct_entry is not None:
        feats.append(structure_features(struct_entry["structure"]))
        names.extend(STRUCT_NAMES)
    # cheap tabular context from parsed data
    for col in ["scf_gap", "scf_vbm", "scf_cbm", "nsites"]:
        if col in row.index:
            v = row[col]
            try:
                fv = float(v)
            except Exception:
                fv = np.nan
            feats.append(np.array([fv]))
            names.append(col)
    # handle nan-safe
    vec = np.concatenate(feats).astype(float)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec, names
