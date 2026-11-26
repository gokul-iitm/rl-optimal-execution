r"""Discrete-time Almgren-Chriss market with optional liquidity regimes.

A trader must sell X shares over N periods of length tau = T/N. Before period
k the liquidity regime r_k is observed, then the trader sells n_k shares:

    execution price    S~_k = S_{k-1} - eps - eta[r_k] * n_k / tau      (temporary impact)
    mid-price          S_k  = S_{k-1} + sigma*sqrt(tau)*xi_k - gamma*n_k  (permanent impact)
    holdings           x_k  = x_{k-1} - n_k,   x_0 = X,   x_N = 0

Implementation shortfall IS = X*S_0 - sum_k n_k * S~_k. Summing by parts
gives, for any policy that does not look into the future,

    E[IS] = gamma*X^2/2 + eps*X + sum_k E[ eta~[r_k]/tau * n_k^2 ],   eta~ = eta - gamma*tau/2

and the price risk carried between trades is sigma^2*tau*sum_k x_k^2. The
objective (the negative of the RL return) is

    J = E[ IS + lam * sigma^2 * tau * sum_{k=1}^{N-1} x_k^2 ].

With one regime this is the Almgren-Chriss mean-variance problem, and the
static AC schedule is optimal even among adaptive policies. With several
regimes the optimal policy is adaptive, and dp.py computes it exactly.

Default parameters follow the numerical example of Almgren & Chriss (2000).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class MarketParams:
    X: float = 1_000_000.0  # shares to sell
    S0: float = 50.0  # initial price ($)
    T: float = 5.0  # horizon (days)
    N: int = 20  # number of trading periods
    sigma: float = 0.95  # price volatility ($/share/day^0.5)
    gamma: float = 2.5e-7  # permanent impact ($/share^2)
    eta: float = 2.5e-6  # temporary impact ($ day/share^2), base level
    eps: float = 0.0625  # fixed cost per share ($), half the spread
    lam: float = 1e-6  # risk aversion ($^-1)
    # Liquidity regimes: eta multipliers and a Markov transition matrix.
    regime_eta: tuple[float, ...] = (1.0,)
    regime_P: tuple[tuple[float, ...], ...] = ((1.0,),)

    @property
    def tau(self) -> float:
        return self.T / self.N

    @property
    def etas(self) -> np.ndarray:
        return self.eta * np.asarray(self.regime_eta)

    @property
    def eta_tilde(self) -> np.ndarray:
        return self.etas - 0.5 * self.gamma * self.tau

    @property
    def P(self) -> np.ndarray:
        return np.asarray(self.regime_P, dtype=float)

    @property
    def n_regimes(self) -> int:
        return len(self.regime_eta)

    @property
    def stationary(self) -> np.ndarray:
        w, v = np.linalg.eig(self.P.T)
        pi = np.real(v[:, np.argmin(np.abs(w - 1))])
        return pi / pi.sum()

    @property
    def scale(self) -> float:
        """Temporary-impact cost of TWAP at the mean eta: used to normalise rewards."""
        eta_bar = float(self.stationary @ self.eta_tilde)
        return eta_bar * self.X ** 2 / self.T


SINGLE = MarketParams()
# Two regimes with the same average eta: liquid (0.3x) and illiquid (1.7x), sticky.
REGIMES = MarketParams(regime_eta=(0.3, 1.7), regime_P=((0.8, 0.2), (0.2, 0.8)))


@dataclass
class Batch:
    """State of B parallel episodes."""
    k: int
    x: np.ndarray
    S: np.ndarray
    regime: np.ndarray
    cost: np.ndarray = field(default=None)


class ExecutionEnv:
    """Vectorised environment. Actions are the fraction of remaining shares to sell."""

    def __init__(self, params: MarketParams, batch: int, seed: int = 0):
        self.p, self.B = params, batch
        self.rng = np.random.default_rng(seed)

    def reset(self) -> np.ndarray:
        p = self.p
        self.k = 0
        self.x = np.full(self.B, p.X)
        self.S = np.full(self.B, p.S0)
        self.regime = self.rng.choice(p.n_regimes, self.B, p=p.stationary)
        self.shortfall = np.zeros(self.B)
        self.risk = np.zeros(self.B)
        return self.obs()

    def obs(self) -> np.ndarray:
        p = self.p
        onehot = np.eye(p.n_regimes)[self.regime]
        return np.column_stack([np.full(self.B, self.k / p.N), self.x / p.X, onehot]).astype(np.float64)

    @property
    def obs_dim(self) -> int:
        return 2 + self.p.n_regimes

    def step(self, frac: np.ndarray, xi: np.ndarray | None = None, u: np.ndarray | None = None):
        """Sell `frac` of remaining holdings (forced to 1 in the last period).

        Returns (obs, reward, done). Reward is minus the step's shortfall and
        risk penalty, divided by `params.scale`.
        """
        p = self.p
        self.k += 1
        last = self.k == p.N
        frac = np.ones(self.B) if last else np.clip(frac, 0.0, 1.0)
        n = frac * self.x
        eta = p.etas[self.regime]
        exec_px = self.S - p.eps - eta * n / p.tau
        step_is = n * (p.S0 - exec_px)
        self.x = self.x - n
        if xi is None:
            xi = self.rng.standard_normal(self.B)
        self.S = self.S + p.sigma * np.sqrt(p.tau) * xi - p.gamma * n
        risk = p.lam * p.sigma ** 2 * p.tau * self.x ** 2
        self.shortfall += step_is
        self.risk += risk
        if u is None:
            u = self.rng.random(self.B)
        cum = np.cumsum(p.P[self.regime], axis=1)
        self.regime = (u[:, None] > cum).sum(axis=1).clip(max=p.n_regimes - 1)
        reward = -(step_is + risk) / p.scale
        return self.obs(), reward, last


def rollout(params: MarketParams, policy, episodes: int = 20000, seed: int = 123) -> dict:
    """Evaluate `policy(obs, k) -> fraction` with common random numbers (fixed seed)."""
    env = ExecutionEnv(params, episodes, seed=seed)
    obs = env.reset()
    rng = np.random.default_rng(seed + 1)
    xs = [env.x.copy()]
    for k in range(params.N):
        frac = policy(obs, k)
        obs, _, done = env.step(frac, xi=rng.standard_normal(episodes), u=rng.random(episodes))
        xs.append(env.x.copy())
    J = env.shortfall + env.risk
    return {
        "J": float(J.mean()), "J_se": float(J.std(ddof=1) / np.sqrt(episodes)),
        "IS_mean": float(env.shortfall.mean()), "IS_std": float(env.shortfall.std(ddof=1)),
        "J_samples": J, "holdings": np.array(xs),  # shape (N+1, episodes)
    }
