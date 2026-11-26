# Optimal trade execution with reinforcement learning, checked against the exact optimum

When a fund has to sell a large block of shares, selling fast moves the price against it (market impact) and selling slowly leaves it exposed to price risk. Every broker's execution algorithm makes this trade-off, and the classical answer is the **Almgren–Chriss** schedule.

That answer assumes liquidity is constant. In real markets it isn't: some stretches of the day are deep and cheap to trade in, others are thin. This project trains a **PPO agent, written from scratch in NumPy**, to execute the order, and grades it against the true optimum, which I derive and compute exactly. There's no hand-waving about "beating a baseline".

| Market | TWAP | Almgren–Chriss | **PPO (learned)** | Exact optimum |
|---|---:|---:|---:|---:|
| Constant liquidity | +31.4% | **0.00%** (optimal here) | **+0.41%** | 0 |
| Liquidity switches between two regimes | +61.6% | +22.9% | **+0.71%** | 0 |

*Expected cost above the exact optimum. Each figure is averaged over 50,000 held-out episodes; PPO is averaged over 3 training seeds (seed-to-seed s.d. under 0.1%). Each seed trains in about 30 s on a laptop CPU (1M environment steps).*

- With constant liquidity, PPO **rediscovers Almgren–Chriss** without being told the formula.
- When liquidity varies, Almgren–Chriss costs **22.9% more than the optimum**. PPO learns to sell into liquidity and gets within 0.7% of it.

<p align="center"><img src="results/two_regimes_policy.png" width="720" alt="Fraction of remaining shares sold each period: PPO tracks the exact optimal policy in both regimes; Almgren-Chriss ignores the regime."></p>

## Why this isn't just "RL on a toy"

RL papers on trading often report a reward curve going up and stop there. Here every claim is checked against something exact:

1. **The simulator is checked against theory.** The Monte Carlo expected cost of TWAP and of the optimal policy matches the closed-form expressions within 4 standard errors (`tests/test_benchmarks.py`).
2. **The optimum is checked twice.** With one regime, the dynamic-programming solution reproduces the Almgren–Chriss closed form to 10⁻¹². With several regimes, it beats 200 random perturbations, scored by an exact (not sampled) evaluator.
3. **The learning code is checked.** The hand-written gradients of the MLP and of the PPO clipped-surrogate loss match finite differences to about 10⁻⁷.
4. **The agent is judged on held-out randomness.** Evaluation uses a seed never seen in training, with common random numbers across all policies, so differences between policies aren't sampling noise.

## The model

A trader must sell $X$ shares over $N$ periods of length $\tau = T/N$. Before period $k$ the liquidity regime $r_k$ is observed (a Markov chain with transition matrix $P$), then the trader sells $n_k$ shares:

$$\tilde S_k = S_{k-1} - \epsilon - \eta_{r_k}\,\frac{n_k}{\tau}\qquad S_k = S_{k-1} + \sigma\sqrt{\tau}\,\xi_k - \gamma\, n_k \qquad x_k = x_{k-1} - n_k$$

The first equation is the execution price (temporary impact), the second the mid-price (permanent impact plus noise), and the third the holdings, with $x_0 = X$ and $x_N = 0$.

**Expected shortfall.** Summing by parts, the implementation shortfall $\text{IS} = XS_0 - \sum_k n_k \tilde S_k$ satisfies, for every policy that doesn't look into the future,

$$\mathbb E[\text{IS}] = \tfrac12\gamma X^2 + \epsilon X + \sum_k \mathbb E\!\left[\frac{\tilde\eta_{r_k}}{\tau}\,n_k^2\right],\qquad \tilde\eta = \eta - \tfrac12\gamma\tau,$$

because the noise term $-\sigma\sqrt\tau\sum_k \xi_k x_k$ has mean zero when $x_k$ is chosen before $\xi_k$ is revealed. The objective adds a penalty for price risk:

$$J(\pi) = \mathbb E\Big[\text{IS} + \lambda\sigma^2\tau\sum_{k=1}^{N-1} x_k^2\Big].$$

Parameters ($\sigma$, $\eta$, $\gamma$, $\epsilon$) follow the numerical example in Almgren & Chriss (2000): selling 1M shares of a \$50 stock over 5 days in 20 periods, with $\lambda = 10^{-6}$. In the regime market, $\eta$ is $0.3\times$ (liquid) or $1.7\times$ (illiquid) the base value, each regime persists with probability 0.8, and **the average impact is the same as in the constant market**. So Almgren–Chriss with the average $\eta$ is the best possible *static* schedule, a fair baseline.

## The exact optimum

**Almgren–Chriss.** With one regime, the optimal holdings are $x_j = X\,\dfrac{\sinh(\kappa(T-t_j))}{\sinh(\kappa T)}$, where $\dfrac{2}{\tau^2}\big(\cosh\kappa\tau - 1\big) = \dfrac{\lambda\sigma^2}{\tilde\eta}$.

**Dynamic programming with regimes.** Let $V_k(x,r)$ be the optimal cost-to-go. Every cost is quadratic, so $V_k(x,r) = A_k[r]\,x^2$, and the Bellman equation reduces to a scalar recursion:

$$A_{N}[r] = \frac{\tilde\eta_r}{\tau},\qquad B_k[r] = \lambda\sigma^2\tau + \sum_{r'} P_{rr'}A_{k+1}[r'],\qquad n_k^\* = x\,\frac{B_k[r]}{\tilde\eta_r/\tau + B_k[r]},\qquad A_k[r] = \frac{(\tilde\eta_r/\tau)\,B_k[r]}{\tilde\eta_r/\tau + B_k[r]}.$$

So the optimal action is a **fraction of remaining holdings that depends only on time and regime**. With one regime the recursion reproduces the Almgren–Chriss schedule exactly, which the tests confirm.

## The agent

| Choice | Why |
|---|---|
| Action $u \sim \mathcal N(\mu_\theta(s), \sigma^2)$, sell $\text{sigmoid}(u)$ of what's left | Keeps actions feasible (never sells more than held, never buys) with no clipping bias |
| State: time left, shares left, regime (one-hot) | Enough to represent the optimal policy; the agent isn't told that inventory doesn't matter |
| Reward: minus (step shortfall + risk penalty), divided by TWAP's impact cost | Uses the *realised* shortfall, noise included, so the agent learns from the market, not from the formula |
| $\gamma = 1$, GAE($\lambda = 0.95$) | Finite horizon: there's nothing to discount |
| Final period excluded from the policy loss | Everything is sold there, so the action has no effect and would only add gradient noise |
| PPO clip 0.2, 8 epochs, minibatch 1024, Adam with linear LR decay, gradient-norm clip 0.5 | Standard PPO settings, untuned |

The policy and value networks (2 × 64, tanh), backprop, Adam and the PPO loss are all written in NumPy (`src/optex/nn.py`, `src/optex/ppo.py`). The gradient of the clipped objective is derived in the docstring of `ppo.py`.

<p align="center"><img src="results/single_regime_trajectory.png" width="640" alt="Holdings over time with constant liquidity: the PPO trajectory lies on the Almgren-Chriss curve."></p>

<p align="center"><img src="results/sample_episode.png" width="640" alt="One episode: PPO holds back while the market is illiquid and sells heavily during the liquid stretch."></p>

<p align="center"><img src="results/learning_curve.png" width="640" alt="Expected cost during training: PPO drops below Almgren-Chriss within about 130k steps and settles on the exact optimum."></p>

## Limitations, stated plainly

- **The market is a model.** Impact is linear, liquidity has two states, and the agent observes the regime. Real impact is concave and transient, and liquidity has to be estimated. These are the natural next steps, and they're exactly where a closed form stops existing and RL earns its keep.
- **PPO is least accurate late in the order.** In the last few periods the optimal policy sells off rapidly, and PPO's policy is flatter there. By period 13 only about 8% of the shares remain, and cost grows with inventory squared, so this mismatch costs little. That's also why the gradient signal there is weak.
- The risk term is the quadratic-variation penalty $\lambda\sigma^2\tau\sum x_k^2$. With constant liquidity it gives the same optimal schedule as Almgren–Chriss's mean-variance objective, but for adaptive policies the two objectives differ.

## Run it

Requires Python 3.10 or later and NumPy; matplotlib is needed only for the figures.

```bash
pip install -e ".[dev]"
pytest                               # 12 tests, ~5 s
python scripts/run_experiments.py    # trains 3 seeds × 2 markets, writes results/ (~4 min)
```

## Project structure

```
src/optex/market.py        vectorised execution simulator (impact, noise, regimes) + evaluation
src/optex/benchmarks.py    TWAP, Almgren-Chriss closed form, exact DP, exact policy evaluator
src/optex/nn.py            MLP with hand-written backprop, Adam
src/optex/ppo.py           PPO with GAE (NumPy)
scripts/run_experiments.py training, evaluation, figures
tests/                     correctness tests for all of the above
results/                   results.json, figures, trained weights
```

## References

- R. Almgren, N. Chriss. *Optimal execution of portfolio transactions.* Journal of Risk, 2000.
- R. Almgren. *Optimal trading with stochastic liquidity and volatility.* SIAM Journal on Financial Mathematics, 2012.
- D. Bertsimas, A. Lo. *Optimal control of execution costs.* Journal of Financial Markets, 1998.
- Y. Nevmyvaka, Y. Feng, M. Kearns. *Reinforcement learning for optimized trade execution.* ICML 2006.
- J. Schulman et al. *High-dimensional continuous control using generalized advantage estimation.* ICLR 2016.
- J. Schulman et al. *Proximal policy optimization algorithms.* arXiv:1707.06347, 2017.
