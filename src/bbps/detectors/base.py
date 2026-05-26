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

    @abstractmethod
    def target_boxes_batch(self, images: torch.Tensor) -> list[tuple[int, int, int, int] | None]:
        """
        Return one target-class bbox per image as (x1, y1, x2, y2), or None if no target detected.
        """
        raise NotImplementedError
