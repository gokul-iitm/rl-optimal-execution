r"""Proximal Policy Optimization (Schulman et al., 2017), from scratch in NumPy.

Policy: u ~ N(mu_theta(s), sigma^2) with a learned, state-independent log sigma.
The fraction of remaining shares to sell is sigmoid(u), which keeps it in (0, 1).

Loss on a minibatch of M transitions, with r = pi_new(u|s) / pi_old(u|s):

    L_pi = -(1/M) sum min(r*A, clip(r, 1-e, 1+e)*A) - c_ent * H(pi)
    L_v  = (1/(2M)) sum (V_phi(s) - R)^2

Analytic gradients (what `_policy_grads` implements):

    dL/dlog pi = -(1/M) * r * A   where the unclipped term is the active one, else 0
    dlog pi/dmu       = (u - mu) / sigma^2
    dlog pi/dlog sigma = (u - mu)^2 / sigma^2 - 1,     dH/dlog sigma = 1

Advantages use GAE(lambda) with gamma = 1 (finite horizon, no discounting).
Transitions in the final period are excluded from the policy loss, because the
environment sells everything there and the action has no effect.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .market import ExecutionEnv, MarketParams
from .nn import MLP, Adam

LOG2PI = np.log(2 * np.pi)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class PPOConfig:
    n_envs: int = 256
    iterations: int = 300
    epochs: int = 8
    minibatch: int = 1024
    clip: float = 0.2
    gae_lambda: float = 0.95
    lr: float = 3e-4
    lr_final: float = 3e-5
    ent_coef: float = 1e-3
    hidden: int = 64
    init_log_std: float = -0.5
    seed: int = 0


class Agent:
    def __init__(self, obs_dim: int, cfg: PPOConfig, init_bias: float = -2.5):
        rng = np.random.default_rng(cfg.seed)
        self.pi = MLP([obs_dim, cfg.hidden, cfg.hidden, 1], rng, out_scale=0.01)
        self.pi.params[-1][:] = init_bias  # start near selling ~8% of holdings per period
        self.vf = MLP([obs_dim, cfg.hidden, cfg.hidden, 1], rng, out_scale=1.0)
        self.log_std = np.array([cfg.init_log_std])
        self.pi_opt = Adam(self.pi.params + [self.log_std], lr=cfg.lr)
        self.vf_opt = Adam(self.vf.params, lr=cfg.lr)
        self.rng = rng

    def act(self, obs: np.ndarray, deterministic: bool = False):
        mu = self.pi.forward(obs)[:, 0]
        if deterministic:
            return sigmoid(mu), mu, None
        u = mu + np.exp(self.log_std[0]) * self.rng.standard_normal(len(mu))
        logp = -0.5 * ((u - mu) / np.exp(self.log_std[0])) ** 2 - self.log_std[0] - 0.5 * LOG2PI
        return sigmoid(u), u, logp

    def policy(self):
        """Deterministic policy in the benchmark signature policy(obs, k) -> fraction."""
        return lambda obs, k: sigmoid(self.pi.forward(obs)[:, 0])


def _policy_grads(agent: Agent, obs, u, logp_old, adv, clip, ent_coef, mask):
    """Clipped-surrogate loss and its gradients w.r.t. (pi params..., log_std)."""
    mu = agent.pi.forward(obs)[:, 0]
    ls = agent.log_std[0]
    sig2 = np.exp(2 * ls)
    logp = -0.5 * (u - mu) ** 2 / sig2 - ls - 0.5 * LOG2PI
    ratio = np.exp(logp - logp_old)
    M = max(1, int(mask.sum()))
    s1, s2 = ratio * adv, np.clip(ratio, 1 - clip, 1 + clip) * adv
    loss = -(np.minimum(s1, s2) * mask).sum() / M - ent_coef * ls
    active = ~(((adv > 0) & (ratio > 1 + clip)) | ((adv < 0) & (ratio < 1 - clip)))
    d_logp = -(ratio * adv) * active * mask / M
    d_mu = d_logp * (u - mu) / sig2
    d_ls = float((d_logp * ((u - mu) ** 2 / sig2 - 1.0)).sum()) - ent_coef
    grads = agent.pi.backward(d_mu[:, None])
    clipfrac = float(((~active) & (mask > 0)).sum() / M)
    approx_kl = float(((logp_old - logp) * mask).sum() / M)
    return loss, grads + [np.array([d_ls])], clipfrac, approx_kl


def train(params: MarketParams, cfg: PPOConfig = PPOConfig(), log_every: int = 25, eval_fn=None):
    env = ExecutionEnv(params, cfg.n_envs, seed=cfg.seed + 1000)
    agent = Agent(env.obs_dim, cfg)
    N, B = params.N, cfg.n_envs
    history = []
    for it in range(cfg.iterations):
        frac_lr = it / max(1, cfg.iterations - 1)
        lr = cfg.lr + (cfg.lr_final - cfg.lr) * frac_lr
        agent.pi_opt.lr = agent.vf_opt.lr = lr

        obs_buf = np.zeros((N, B, env.obs_dim)); u_buf = np.zeros((N, B)); lp_buf = np.zeros((N, B))
        rew_buf = np.zeros((N, B)); val_buf = np.zeros((N + 1, B))
        obs = env.reset()
        for k in range(N):
            frac, u, logp = agent.act(obs)
            obs_buf[k], u_buf[k], lp_buf[k] = obs, u, logp
            val_buf[k] = agent.vf.forward(obs)[:, 0]
            obs, rew, _ = env.step(frac)
            rew_buf[k] = rew
        # GAE with gamma = 1 and terminal value 0.
        adv = np.zeros((N, B)); last = np.zeros(B)
        for k in range(N - 1, -1, -1):
            delta = rew_buf[k] + val_buf[k + 1] - val_buf[k]
            last = delta + cfg.gae_lambda * last
            adv[k] = last
        ret = adv + val_buf[:N]
        policy_mask = np.ones((N, B)); policy_mask[N - 1] = 0.0

        flat = lambda a: a.reshape(N * B, *a.shape[2:])
        O, U, LP, A, R, PM = map(flat, (obs_buf, u_buf, lp_buf, adv, ret, policy_mask))
        m = PM > 0
        A = np.where(m, (A - A[m].mean()) / (A[m].std() + 1e-8), 0.0)

        stats = []
        for _ in range(cfg.epochs):
            perm = env.rng.permutation(N * B)
            for s in range(0, N * B, cfg.minibatch):
                idx = perm[s:s + cfg.minibatch]
                loss, grads, cf, kl = _policy_grads(agent, O[idx], U[idx], LP[idx], A[idx], cfg.clip, cfg.ent_coef, PM[idx])
                agent.pi_opt.step(grads)
                v = agent.vf.forward(O[idx])[:, 0]
                agent.vf_opt.step(agent.vf.backward(((v - R[idx]) / len(idx))[:, None]))
                stats.append((loss, cf, kl))
        ep_return = float(rew_buf.sum(axis=0).mean())
        row = dict(iteration=it, steps=(it + 1) * N * B, train_return=ep_return,
                   train_J=-ep_return * params.scale, log_std=float(agent.log_std[0]),
                   clipfrac=float(np.mean([s[1] for s in stats])), approx_kl=float(np.mean([s[2] for s in stats])))
        if eval_fn is not None and (it % log_every == 0 or it == cfg.iterations - 1):
            row["eval_J"] = eval_fn(agent.policy())
        history.append(row)
        if log_every and (it % log_every == 0 or it == cfg.iterations - 1):
            print(f"it {it:4d}  steps {row['steps']:>9,}  train J {row['train_J']:>12,.0f}"
                  + (f"  eval J {row['eval_J']:>12,.0f}" if "eval_J" in row else "")
                  + f"  std {np.exp(row['log_std']):.3f}  clip {row['clipfrac']:.2f}  kl {row['approx_kl']:.4f}", flush=True)
    return agent, history
