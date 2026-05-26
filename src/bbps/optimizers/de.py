from __future__ import annotations

import torch

from bbps.optimizers.base import ZOOptimizer

class DEOptimizer(ZOOptimizer):
    """
    Differential Evolution (DE) optimizer for black-box minimization.
    SOTA for high-dimensional black-box patch generation.
    """

    def __init__(self, population: int, F: float = 0.5, CR: float = 0.9, bounds: tuple[float, float] | None = None) -> None:
        if population < 4:
            raise ValueError("DE requires population >= 4")
        self.population = population
        self.F = F
        self.CR = CR
        self.bounds = bounds
        
        self.pop = None
        self.fitness = None

    def step(self, param_vector: torch.Tensor, evaluate_fn, evaluate_batch_fn=None) -> tuple[torch.Tensor, float]:
        device = param_vector.device
        dtype = param_vector.dtype
        dim = param_vector.shape[0]

        # Initialize population if not done
        if self.pop is None:
            self.pop = torch.empty((self.population, dim), device=device, dtype=dtype)
            self.pop[0] = param_vector.clone()
            if self.bounds is not None:
                low, high = self.bounds
                self.pop[1:] = low + torch.rand((self.population - 1, dim), device=device, dtype=dtype) * (high - low)
            else:
                # Default to normal distribution around the initial vector
                self.pop[1:] = param_vector.unsqueeze(0) + torch.randn((self.population - 1, dim), device=device, dtype=dtype) * 0.1

        # Because the objective function contains stochastic Expectation Over Transformation (EoT),
        # a vector might get a "lucky" low score and become an immortal trap.
        # We MUST re-evaluate the current population's fitness at every step to ensure fair comparison.
        # To compare parent vs trial fairly, evaluate both with the same RNG seed, but isolate
        # that RNG usage so DE mutation randomness is unaffected.
        eval_seed = torch.randint(0, 2**32 - 1, (1,)).item()
        rng_devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=rng_devices, enabled=True):
            torch.manual_seed(eval_seed)
            if evaluate_batch_fn is not None:
                self.fitness = evaluate_batch_fn(self.pop).to(device, dtype=torch.float32)
            else:
                self.fitness = torch.tensor([evaluate_fn(p) for p in self.pop], device=device, dtype=torch.float32)

        # Mutation and Crossover (Vectorized)
        trials = torch.empty_like(self.pop)

        for i in range(self.population):
            # Select 3 distinct random indices different from i
            candidates = [idx for idx in range(self.population) if idx != i]
            r1, r2, r3 = torch.tensor(candidates)[torch.randperm(len(candidates))[:3]]
            
            # Mutation
            mutant = self.pop[r1] + self.F * (self.pop[r2] - self.pop[r3])
            
            # Crossover (Binomial)
            cross_points = torch.rand(dim, device=device) < self.CR
            # Ensure at least one parameter is changed
            j_rand = torch.randint(0, dim, (1,), device=device).item()
            cross_points[j_rand] = True
            
            trial = torch.where(cross_points, mutant, self.pop[i])
            
            # Apply bounds
            if self.bounds is not None:
                trial = torch.clamp(trial, self.bounds[0], self.bounds[1])
                
            trials[i] = trial

        # Selection: evaluate trials under the same EoT randomness as parents.
        with torch.random.fork_rng(devices=rng_devices, enabled=True):
            torch.manual_seed(eval_seed)
            if evaluate_batch_fn is not None:
                trial_fitness = evaluate_batch_fn(trials).to(device, dtype=torch.float32)
            else:
                trial_fitness = torch.tensor([evaluate_fn(t) for t in trials], device=device, dtype=torch.float32)

        improved = trial_fitness < self.fitness
        self.pop[improved] = trials[improved]
        self.fitness[improved] = trial_fitness[improved]

        # The true best vector should be tracked across all steps
        best_idx = torch.argmin(self.fitness)
        best_vector = self.pop[best_idx].clone()
        mean_loss = float(self.fitness.mean().item())

        return best_vector, mean_loss
