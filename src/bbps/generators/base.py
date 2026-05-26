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

    def render_patch_batch(self, params_batch: list[dict[str, torch.Tensor]]) -> torch.Tensor:
        """
        Return patch tensor batch [N, 3, H, W] in [0, 1].
        Default fallback calls render_patch one-by-one.
        """
        patches = [self.render_patch(params) for params in params_batch]
        return torch.stack(patches, dim=0)

    @abstractmethod
    def regularization(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError
