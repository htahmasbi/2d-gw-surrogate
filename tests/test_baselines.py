import numpy as np
import pandas as pd

from gw2d.baselines import IdentityBaseline, LinearBaseline
from gw2d.data import anion_family, chemsys
from gw2d.evaluate import cross_validate, summarize_cv


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    pbe = rng.uniform(0.2, 6.0, n)
    fam = rng.choice(["oxide", "telluride"], n)
    y = 1.6 * pbe + 0.5 + np.where(fam == "oxide", 0.4, -0.3)
    df = pd.DataFrame({"scf_gap": pbe, "family": fam, "formula": [f"F{i}" for i in range(n)]})
    return df, y


def test_linear_baseline_recovers_exact_relation():
    df, y = _frame()
    m = LinearBaseline("scf_gap", family=True).fit(df, y)
    assert np.abs(m.predict(df) - y).max() < 1e-8
    plain = LinearBaseline("scf_gap").fit(df, y)
    assert np.abs(plain.predict(df) - y).mean() > 0.1  # the family offset is needed


def test_identity_and_cv_pipeline():
    df, y = _frame()
    preds = cross_validate(lambda: LinearBaseline("scf_gap", family=True), df, y, "formula", n_splits=5, n_repeats=3)
    assert np.isfinite(preds).all()
    res = summarize_cv(preds, y, df.formula.to_numpy(), n_boot=50)
    assert res["all"]["mae"] < 1e-8
    ident = cross_validate(lambda: IdentityBaseline("scf_gap"), df, y, "formula", 5, 2)
    assert summarize_cv(ident, y, df.formula.to_numpy(), n_boot=50)["all"]["mae"] > 1.0


def test_family_and_chemsys_helpers():
    assert anion_family("Cu2Br2") == "bromide"
    assert anion_family("Mg2P2S6") == "sulfide"      # S comes before P in the order
    assert anion_family("O6Pd2Se2") == "oxide"       # O before Se
    assert anion_family("Li2Ge") == "other"
    assert chemsys("Br2Cu2") == "Br-Cu"
