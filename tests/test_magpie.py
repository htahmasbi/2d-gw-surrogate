import numpy as np
import pytest

matminer = pytest.importorskip("matminer")  # magpie features are an optional dependency

from gw2d.magpie import magpie_feature_names, magpie_features, magpie_matrix  # noqa: E402


def test_feature_count_and_determinism():
    names = magpie_feature_names()
    assert len(names) == 132
    v1 = magpie_features("MoS2")
    v2 = magpie_features("MoS2")
    assert v1.shape == (132,)
    assert np.array_equal(v1, v2)  # cached, same object content
    assert np.isfinite(v1).all()  # no NaN/inf leaked through


def test_different_formulas_differ():
    a = magpie_features("MoS2")
    b = magpie_features("WSe2")
    assert not np.array_equal(a, b)


def test_matrix_matches_rowwise():
    formulas = ["MoS2", "WSe2", "MoS2"]
    mat = magpie_matrix(formulas)
    assert mat.shape == (3, 132)
    assert np.array_equal(mat[0], mat[2])  # repeated formula -> identical row
