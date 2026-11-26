import numpy as np
import pytest

from optex.benchmarks import (ac_expected_objective, ac_holdings, ac_policy, dp_expected_objective, dp_policy,
                              dp_solution, fraction_policy_objective, twap_policy)
from optex.market import REGIMES, SINGLE, MarketParams, rollout


def test_dp_equals_almgren_chriss_with_one_regime():
    x = ac_holdings(SINGLE)
    ac_frac = 1 - x[1:-1] / x[:-2]
    _, frac = dp_solution(SINGLE)
    np.testing.assert_allclose(frac[:-1, 0], ac_frac, atol=1e-12)
    assert dp_expected_objective(SINGLE) == pytest.approx(ac_expected_objective(SINGLE), rel=1e-12)


@pytest.mark.parametrize("p", [SINGLE, REGIMES, MarketParams(N=10, lam=5e-6, regime_eta=(0.5, 1.0, 2.0),
                                                              regime_P=((0.7, 0.2, 0.1), (0.1, 0.8, 0.1), (0.1, 0.2, 0.7)))])
def test_dp_beats_every_perturbation(p):
    _, frac = dp_solution(p)
    best = fraction_policy_objective(p, frac)
    assert best == pytest.approx(dp_expected_objective(p), rel=1e-12)
    rng = np.random.default_rng(0)
    for _ in range(200):
        f = np.clip(frac + rng.normal(0, 0.02, frac.shape), 0, 1)
        f[-1] = 1.0
        assert fraction_policy_objective(p, f) >= best - 1e-6


@pytest.mark.parametrize("p", [SINGLE, REGIMES])
def test_monte_carlo_matches_exact_objective(p):
    r = rollout(p, dp_policy(p), episodes=40_000, seed=5)
    assert abs(r["J"] - dp_expected_objective(p)) < 4 * r["J_se"]


def test_twap_expected_shortfall_formula():
    p = SINGLE
    r = rollout(p, twap_policy(p), episodes=40_000, seed=3)
    n = np.full(p.N, p.X / p.N)
    expected_is = 0.5 * p.gamma * p.X ** 2 + p.eps * p.X + p.eta_tilde[0] / p.tau * np.sum(n ** 2)
    se = r["IS_std"] / np.sqrt(40_000)
    assert abs(r["IS_mean"] - expected_is) < 4 * se


def test_everything_is_sold():
    for pol in (twap_policy(REGIMES), ac_policy(REGIMES), dp_policy(REGIMES)):
        r = rollout(REGIMES, pol, episodes=100)
        assert np.allclose(r["holdings"][-1], 0.0)


def test_adaptive_policy_beats_static_when_liquidity_varies():
    assert dp_expected_objective(REGIMES) < 0.85 * ac_expected_objective(SINGLE)
