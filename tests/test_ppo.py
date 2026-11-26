import numpy as np

from optex.benchmarks import dp_expected_objective
from optex.market import SINGLE, rollout
from optex.nn import MLP
from optex.ppo import Agent, PPOConfig, _policy_grads, train


def _check(f, params, grads, rng, n=6):
    worst = 0.0
    for p, g in zip(params, grads):
        for _ in range(n):
            i = tuple(rng.integers(0, s) for s in p.shape)
            o = p[i]; h = 1e-6
            p[i] = o + h; a = f(); p[i] = o - h; b = f(); p[i] = o
            num = (a - b) / (2 * h)
            if abs(num) > 1e-7:
                worst = max(worst, abs(num - g[i]) / abs(num))
    return worst


def test_mlp_backprop_matches_finite_differences():
    rng = np.random.default_rng(0)
    net = MLP([4, 8, 8, 1], rng)
    X, Y = rng.standard_normal((16, 4)), rng.standard_normal(16)
    loss = lambda: 0.5 * np.mean((net.forward(X)[:, 0] - Y) ** 2)
    out = net.forward(X)[:, 0]
    grads = net.backward(((out - Y) / len(Y))[:, None])
    assert _check(loss, net.params, grads, rng) < 1e-5


def test_ppo_policy_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    ag = Agent(4, PPOConfig(hidden=8, seed=3), init_bias=0.0)
    for p in ag.pi.params:
        p[:] = rng.standard_normal(p.shape) * 0.5
    M = 32
    O, U = rng.standard_normal((M, 4)), rng.standard_normal(M)
    LP, A = rng.standard_normal(M) - 1, rng.standard_normal(M)
    PM = (rng.random(M) > 0.2).astype(float)
    f = lambda: _policy_grads(ag, O, U, LP, A, 0.2, 1e-2, PM)[0]
    _, grads, _, _ = _policy_grads(ag, O, U, LP, A, 0.2, 1e-2, PM)
    assert _check(f, ag.pi.params + [ag.log_std], grads, rng) < 1e-5


def test_short_ppo_run_gets_close_to_optimum():
    agent, _ = train(SINGLE, PPOConfig(iterations=40, n_envs=128, seed=0), log_every=0)
    J = rollout(SINGLE, agent.policy(), episodes=20_000, seed=11)["J"]
    assert J < 1.05 * dp_expected_objective(SINGLE)
