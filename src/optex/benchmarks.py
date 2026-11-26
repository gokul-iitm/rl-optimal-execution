r"""Policies with known answers: TWAP, the Almgren-Chriss closed form, and the
exact dynamic-programming optimum for the regime-switching market.

Almgren-Chriss (discrete time). Let eta~ = eta - gamma*tau/2 and
kappa~^2 = lam*sigma^2/eta~. The optimal holdings are

    x_j = X * sinh(kappa*(T - t_j)) / sinh(kappa*T),   t_j = j*tau,

where kappa solves  (2/tau^2) * (cosh(kappa*tau) - 1) = kappa~^2.

Exact DP. Write V_k(x, r) for the optimal cost-to-go with x shares left
before period k in regime r. The per-period cost is quadratic in n and the
risk penalty is quadratic in x - n, so V_k(x, r) = A_k[r] * x^2, with

    A_N[r]   = eta~[r] / tau                                (sell everything)
    B_k[r]   = lam*sigma^2*tau + sum_r' P[r, r'] * A_{k+1}[r']
    n*_k     = x * B_k[r] / (eta~[r]/tau + B_k[r])
    A_k[r]   = (eta~[r]/tau) * B_k[r] / (eta~[r]/tau + B_k[r]).

So the optimal action is a fraction of holdings that depends only on the
period and the regime. With one regime it reproduces the AC schedule
(tests/test_benchmarks.py checks this to machine precision).
"""
from __future__ import annotations

import numpy as np

from .market import MarketParams


def twap_policy(p: MarketParams):
    return lambda obs, k: np.full(len(obs), 1.0 / (p.N - k))


def ac_kappa(p: MarketParams, eta_tilde: float) -> float:
    kt2 = p.lam * p.sigma ** 2 / eta_tilde
    return float(np.arccosh(1 + 0.5 * kt2 * p.tau ** 2) / p.tau)


def ac_holdings(p: MarketParams, eta_tilde: float | None = None) -> np.ndarray:
    """AC holdings x_0..x_N. Uses the stationary-average eta~ unless one is given."""
    if eta_tilde is None:
        eta_tilde = float(p.stationary @ p.eta_tilde)
    kappa = ac_kappa(p, eta_tilde)
    t = np.arange(p.N + 1) * p.tau
    return p.X * np.sinh(kappa * (p.T - t)) / np.sinh(kappa * p.T)


def ac_policy(p: MarketParams):
    x = ac_holdings(p)
    fr = np.ones(p.N)
    fr[:-1] = 1 - x[1:-1] / x[:-2]  # fraction of what is left
    return lambda obs, k: np.full(len(obs), fr[k])


def ac_expected_objective(p: MarketParams) -> float:
    """Closed-form J for the AC schedule in a single-regime market."""
    x = ac_holdings(p)
    n = -np.diff(x)
    eta_t = float(p.stationary @ p.eta_tilde)
    return 0.5 * p.gamma * p.X ** 2 + p.eps * p.X + eta_t / p.tau * np.sum(n ** 2) \
        + p.lam * p.sigma ** 2 * p.tau * np.sum(x[1:-1] ** 2)


def dp_solution(p: MarketParams) -> tuple[np.ndarray, np.ndarray]:
    """Return (A, frac): A[k, r] cost-to-go coefficient, frac[k, r] optimal fraction to sell."""
    N, R = p.N, p.n_regimes
    c = p.eta_tilde / p.tau
    A = np.zeros((N + 1, R))
    frac = np.ones((N, R))
    A[N - 1] = c  # last period, index N-1 (0-based), sells everything
    for k in range(N - 2, -1, -1):
        B = p.lam * p.sigma ** 2 * p.tau + p.P @ A[k + 1]
        frac[k] = B / (c + B)
        A[k] = c * B / (c + B)
    return A, frac


def dp_policy(p: MarketParams):
    _, frac = dp_solution(p)
    def pol(obs, k):
        r = np.argmax(obs[:, 2:], axis=1)
        return frac[k, r]
    return pol


def dp_expected_objective(p: MarketParams) -> float:
    A, _ = dp_solution(p)
    return 0.5 * p.gamma * p.X ** 2 + p.eps * p.X + float(p.stationary @ A[0]) * p.X ** 2


def fraction_policy_objective(p: MarketParams, frac: np.ndarray) -> float:
    """Exact J for any policy that sells frac[k, r] of holdings in period k, regime r.

    Same quadratic recursion as the DP but with the action fixed:
        C_k[r] = (eta~[r]/tau) f^2 + (1 - f)^2 * (lam sigma^2 tau + sum_r' P[r, r'] C_{k+1}[r'])
    Used to check that the DP policy is optimal against perturbations.
    """
    c = p.eta_tilde / p.tau
    C = c.copy()  # last period: sell everything
    for k in range(p.N - 2, -1, -1):
        f = frac[k]
        C = c * f ** 2 + (1 - f) ** 2 * (p.lam * p.sigma ** 2 * p.tau + p.P @ C)
    return 0.5 * p.gamma * p.X ** 2 + p.eps * p.X + float(p.stationary @ C) * p.X ** 2
