from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class DetectorAdapter(ABC):
    @abstractmethod
    def score_batch(self, images: torch.Tensor) -> torch.Tensor:
        """
        Return one score per image (higher => detector is more confident on target class).
        Objective for attack training is to minimize this score.
        """
        raise NotImplementedError
