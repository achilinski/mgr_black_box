from __future__ import annotations

import torch

from bbps.optimizers.base import ZOOptimizer

class NESOptimizer(ZOOptimizer):
    """
    Simple antithetic NES update for black-box minimization.
    """

    def __init__(self, population: int, sigma: float, lr: float) -> None:
        if population < 1:
            raise ValueError("population must be >= 1")
        self.population = population
        self.sigma = sigma
        self.lr = lr

    def step(self, param_vector: torch.Tensor, evaluate_fn) -> tuple[torch.Tensor, float]:
        eps = torch.randn((self.population,) + tuple(param_vector.shape), device=param_vector.device)

        losses_plus = []
        losses_minus = []

        for i in range(self.population):
            p_plus = param_vector + self.sigma * eps[i]
            p_minus = param_vector - self.sigma * eps[i]
            losses_plus.append(float(evaluate_fn(p_plus)))
            losses_minus.append(float(evaluate_fn(p_minus)))

        l_plus = torch.tensor(losses_plus, device=param_vector.device, dtype=torch.float32)
        l_minus = torch.tensor(losses_minus, device=param_vector.device, dtype=torch.float32)
        centered = (l_plus - l_minus)

        grad_est = torch.zeros_like(param_vector)
        for i in range(self.population):
            grad_est += centered[i] * eps[i]
        grad_est /= (2.0 * self.population * self.sigma)

        new_vector = param_vector - self.lr * grad_est
        mean_loss = float(((l_plus + l_minus) * 0.5).mean().item())
        return new_vector, mean_loss
