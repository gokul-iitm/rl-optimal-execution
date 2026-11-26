"""Train PPO on both markets (several seeds), evaluate every policy, write results/ and figures.

    python scripts/run_experiments.py              # full run (~4 min on a laptop CPU)
    python scripts/run_experiments.py --quick      # 1 seed, fewer iterations
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from optex.benchmarks import (ac_holdings, ac_policy, dp_expected_objective, dp_policy, dp_solution,  # noqa: E402
                              twap_policy)
from optex.market import REGIMES, SINGLE, ExecutionEnv, rollout  # noqa: E402
from optex.ppo import PPOConfig, sigmoid, train  # noqa: E402

OUT = ROOT / "results"
EVAL_EPISODES = 50_000
EVAL_SEED = 2026  # never used in training

INK, ACC, AC_C, TW_C, DP_C = "#1b1b1b", "#d1495b", "#00798c", "#b0b0b0", "#1b1b1b"


def evaluate(p, policy):
    r = rollout(p, policy, episodes=EVAL_EPISODES, seed=EVAL_SEED)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = [0] if args.quick else [0, 1, 2]
    iters = 80 if args.quick else 200
    OUT.mkdir(exist_ok=True)
    results, curves, agents = {}, {}, {}

    for name, p in [("single_regime", SINGLE), ("two_regimes", REGIMES)]:
        print(f"\n=== {name} ===")
        const = 0.5 * p.gamma * p.X ** 2 + p.eps * p.X  # schedule-independent part of J
        bench = {k: evaluate(p, pol) for k, pol in
                 [("TWAP", twap_policy(p)), ("Almgren-Chriss", ac_policy(p)), ("DP optimum", dp_policy(p))]}
        ppo_runs, curves[name] = [], []
        for s in seeds:
            t0 = time.time()
            agent, hist = train(p, PPOConfig(iterations=iters, seed=s), log_every=25,
                                eval_fn=lambda pol: rollout(p, pol, episodes=10_000, seed=99)["J"])
            ev = evaluate(p, agent.policy())
            ev["train_seconds"] = time.time() - t0
            ppo_runs.append(ev)
            curves[name].append([(h["steps"], h["eval_J"]) for h in hist if "eval_J" in h])
            agents[(name, s)] = agent
            np.savez(OUT / f"ppo_{name}_seed{s}.npz", *agent.pi.params, log_std=agent.log_std)
        dp_J = bench["DP optimum"]["J"]
        rows = {}
        for k, r in bench.items():
            rows[k] = dict(J=r["J"], J_se=r["J_se"], IS_mean=r["IS_mean"], IS_std=r["IS_std"])
        Js = np.array([r["J"] for r in ppo_runs])
        rows["PPO (ours)"] = dict(J=float(Js.mean()), J_seed_sd=float(Js.std(ddof=1)) if len(Js) > 1 else 0.0,
                                  J_se=float(np.mean([r["J_se"] for r in ppo_runs])),
                                  IS_mean=float(np.mean([r["IS_mean"] for r in ppo_runs])),
                                  IS_std=float(np.mean([r["IS_std"] for r in ppo_runs])),
                                  per_seed_J=Js.tolist(),
                                  train_seconds=float(np.mean([r["train_seconds"] for r in ppo_runs])))
        for k, v in rows.items():
            v["gap_to_optimum_pct"] = 100 * (v["J"] - dp_J) / dp_J
            v["gap_controllable_pct"] = 100 * (v["J"] - dp_J) / (dp_J - const)
        results[name] = dict(rows=rows, analytic_DP_J=dp_expected_objective(p), constant_cost=const,
                             eval_episodes=EVAL_EPISODES, seeds=seeds, iterations=iters,
                             env_steps_per_seed=iters * PPOConfig().n_envs * p.N)
        for k, v in rows.items():
            print(f"  {k:16s} J = {v['J']:>12,.0f}   gap to optimum {v['gap_to_optimum_pct']:+6.2f}%")

    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    make_figures(results, curves, agents)
    print("\nWrote", OUT / "results.json")


def make_figures(results, curves, agents):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888", "figure.dpi": 130})

    # 1. Single regime: holdings, AC closed form vs PPO.
    p = SINGLE
    t = np.arange(p.N + 1) * p.tau
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for pol, lab, c, ls, lw in [(twap_policy(p), "TWAP", TW_C, "-", 2), (ac_policy(p), "Almgren-Chriss (closed form)", AC_C, "-", 6)]:
        ax.plot(t, rollout(p, pol, episodes=2, seed=1)["holdings"][:, 0] / 1e3, color=c, ls=ls, lw=lw, alpha=0.5 if lw > 3 else 1, label=lab)
    x = rollout(p, agents[("single_regime", 0)].policy(), episodes=2, seed=1)["holdings"][:, 0]
    ax.plot(t, x / 1e3, "o-", color=ACC, lw=1.6, ms=4, label="PPO (learned)")
    ax.set_xlabel("time (days)"); ax.set_ylabel("shares left (thousands)")
    ax.set_title("One liquidity regime: PPO rediscovers Almgren-Chriss", loc="left", fontsize=12)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "single_regime_trajectory.png"); plt.close(fig)

    # 2. Two regimes: fraction sold per period, DP vs PPO, per regime.
    p = REGIMES
    _, frac = dp_solution(p)
    agent = agents[("two_regimes", 0)]
    k = np.arange(p.N - 1)
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for r, lab, c in [(0, "liquid", ACC), (1, "illiquid", AC_C)]:
        obs = np.column_stack([k / p.N, np.full(len(k), 0.5), np.eye(2)[np.full(len(k), r)]])
        ax.plot(k, frac[:-1, r], color=c, lw=6, alpha=0.35, label=f"exact optimum, {lab}")
        ax.plot(k, sigmoid(agent.pi.forward(obs)[:, 0]), "o-", color=c, ms=4, lw=1.4, label=f"PPO, {lab}")
    xa = ac_holdings(p); ax.plot(k, 1 - xa[1:-1] / xa[:-2], "--", color=INK, lw=1.2, label="Almgren-Chriss (ignores regime)")
    ax.set_xticks(range(0, p.N - 1, 3)); ax.set_xlabel("period k"); ax.set_ylabel("fraction of remaining shares sold")
    ax.set_title("Two regimes: PPO learns to sell into liquidity", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "two_regimes_policy.png"); plt.close(fig)

    # 3. Learning curves (two regimes).
    res = results["two_regimes"]["rows"]
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for i, c in enumerate(curves["two_regimes"]):
        s, J = np.array(c).T
        ax.plot(s / 1e6, J / 1e6, color=ACC, alpha=0.9 if i == 0 else 0.45, lw=1.5, label="PPO (3 seeds)" if i == 0 else None)
    ax.axhline(res["Almgren-Chriss"]["J"] / 1e6, color=AC_C, ls="--", lw=1.2, label="Almgren-Chriss")
    ax.axhline(res["DP optimum"]["J"] / 1e6, color=INK, lw=1.2, label="exact optimum (DP)")
    ax.set_xlabel("environment steps (millions)"); ax.set_ylabel("expected cost J ($ millions)")
    ax.set_title("Learning curve, two-regime market", loc="left", fontsize=12)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "learning_curve.png"); plt.close(fig)

    # 4. One sample path: regime sequence and holdings, AC vs PPO.
    env_seed = 7
    def path(policy):
        env = ExecutionEnv(p, 1, seed=env_seed); obs = env.reset(); rng = np.random.default_rng(env_seed)
        xs, regs = [env.x[0]], []
        for kk in range(p.N):
            regs.append(env.regime[0])
            obs, _, _ = env.step(policy(obs, kk), xi=rng.standard_normal(1), u=rng.random(1))
            xs.append(env.x[0])
        return np.array(xs), np.array(regs)
    xa_path, regs = path(ac_policy(p)); xp_path, _ = path(agent.policy())
    t = np.arange(p.N + 1) * p.tau
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for kk, r in enumerate(regs):
        if r == 0:
            ax.axvspan(t[kk], t[kk + 1], color=ACC, alpha=0.08, lw=0)
    ax.step(t, xa_path / 1e3, where="post", color=AC_C, lw=1.6, label="Almgren-Chriss")
    ax.step(t, xp_path / 1e3, where="post", color=ACC, lw=1.8, label="PPO")
    ax.set_xlabel("time (days)  ·  shaded = liquid regime"); ax.set_ylabel("shares left (thousands)")
    ax.set_title("One episode: PPO sells hard while liquidity lasts", loc="left", fontsize=12)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "sample_episode.png"); plt.close(fig)


if __name__ == "__main__":
    main()
