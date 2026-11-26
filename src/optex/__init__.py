"""optex: optimal trade execution with reinforcement learning, verified against exact optima."""
from .market import REGIMES, SINGLE, ExecutionEnv, MarketParams, rollout

__all__ = ["MarketParams", "ExecutionEnv", "rollout", "SINGLE", "REGIMES"]
__version__ = "0.1.0"
