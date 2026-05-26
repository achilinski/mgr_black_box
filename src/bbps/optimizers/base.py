from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class ZOOptimizer(ABC):
    @abstractmethod
    def step(self, param_vector: torch.Tensor, evaluate_fn, evaluate_batch_fn=None):
        raise NotImplementedError
