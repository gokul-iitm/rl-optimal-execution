"""A small multilayer perceptron with hand-written backprop and Adam (NumPy only)."""
from __future__ import annotations

import numpy as np


class MLP:
    """tanh hidden layers, linear output. Parameters live in `self.params` (list of arrays)."""

    def __init__(self, sizes: list[int], rng: np.random.Generator, out_scale: float = 1.0):
        self.params: list[np.ndarray] = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            last = i == len(sizes) - 2
            W = rng.standard_normal((a, b)) * np.sqrt(1.0 / a) * (out_scale if last else 1.0)
            self.params += [W, np.zeros(b)]
        self.n_layers = len(sizes) - 1

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._acts = [x]
        h = x
        for i in range(self.n_layers):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            z = h @ W + b
            h = z if i == self.n_layers - 1 else np.tanh(z)
            self._acts.append(h)
        return h

    def backward(self, d_out: np.ndarray) -> list[np.ndarray]:
        """Gradients of sum(d_out * output) w.r.t. params, for the last forward call."""
        grads = [None] * len(self.params)
        d = d_out
        for i in range(self.n_layers - 1, -1, -1):
            h_in, h_out = self._acts[i], self._acts[i + 1]
            if i != self.n_layers - 1:
                d = d * (1.0 - h_out ** 2)  # tanh'
            grads[2 * i] = h_in.T @ d
            grads[2 * i + 1] = d.sum(axis=0)
            d = d @ self.params[2 * i].T
        return grads


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 3e-4, betas=(0.9, 0.999), eps: float = 1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps = params, lr, betas[0], betas[1], eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray], max_norm: float | None = 0.5) -> float:
        norm = float(np.sqrt(sum(float((g ** 2).sum()) for g in grads)))
        scale = min(1.0, max_norm / (norm + 1e-12)) if max_norm else 1.0
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            g = g * scale
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)
        return norm
