# Target presets. Each target: (column, reliable_mask_column or None, delta_baseline_column or None)
# delta_baseline_column: when delta-learning, model predicts (target - baseline).
#
# TODO(targets): the SOC edges (g0w0_soc_vbm/cbm) still use the scalar-relativistic PBE edges as baseline; add
#   PBE+SOC edges to the exported data (the AiiDA output_parameters have them) and use them here.
# TODO(targets): add the direct gaps (g0w0_gap_direct, g0w0_soc_gap_direct), the SOC shift (g0w0_soc_gap - g0w0_gap)
#   as a separate target, and the evGW0 versions of every target once the new calculations are available.
# TODO(targets): predict CBM - VBM consistency by construction (predict VBM and gap, derive CBM) instead of
#   checking it afterwards.

TARGETS = {
    "g0w0_gap": {"column": "g0w0_gap", "mask": "usable_gap", "baseline": "scf_gap"},
    "g0w0_soc_gap": {"column": "g0w0_soc_gap", "mask": "usable_soc_gap", "baseline": "scf_soc_gap"},  # PBE+SOC fits better than PBE
    "g0w0_vbm": {"column": "g0w0_vbm", "mask": "usable_edges", "baseline": "scf_vbm"},
    "g0w0_cbm": {"column": "g0w0_cbm", "mask": "usable_edges", "baseline": "scf_cbm"},
    "g0w0_soc_vbm": {"column": "g0w0_soc_vbm", "mask": "usable_soc_edges", "baseline": "scf_vbm"},
    "g0w0_soc_cbm": {"column": "g0w0_soc_cbm", "mask": "usable_soc_edges", "baseline": "scf_cbm"},
}

PRESETS = {
    "gap": ["g0w0_gap"],
    "gap-soc": ["g0w0_soc_gap"],
    "edges": ["g0w0_vbm", "g0w0_cbm"],
    "edges-soc": ["g0w0_soc_vbm", "g0w0_soc_cbm"],
    "gap+edges": ["g0w0_gap", "g0w0_vbm", "g0w0_cbm"],
    "gap+edges-soc": ["g0w0_soc_gap", "g0w0_soc_vbm", "g0w0_soc_cbm"],
}


def resolve_targets(names):
    # names can be preset names or direct target names
    out = []
    for n in names:
        if n in PRESETS:
            out.extend(PRESETS[n])
        elif n in TARGETS:
            out.append(n)
        else:
            raise KeyError(f"unknown target/preset: {n}. presets={list(PRESETS)} targets={list(TARGETS)}")
    # dedupe preserve order
    seen = set()
    res = []
    for t in out:
        if t not in seen:
            res.append(t)
            seen.add(t)
    return res
