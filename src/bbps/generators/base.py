from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class GeneratorAdapter(ABC):
    @abstractmethod
    def init_params(self) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def flatten_params(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def unflatten_params(self, vector: torch.Tensor) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def render_patch(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return patch tensor [3, H, W] in [0, 1]."""
        raise NotImplementedError

    @abstractmethod
    def regularization(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError
