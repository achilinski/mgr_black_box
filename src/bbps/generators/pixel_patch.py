from __future__ import annotations

import torch

from bbps.device import resolve_torch_device
from bbps.generators.base import GeneratorAdapter


class PixelPatchGenerator(GeneratorAdapter):
    """
    Direct pixel-space patch generator.
    Optimized parameters are the patch pixels themselves.
    """

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.device = resolve_torch_device(str(cfg["device"]))
        self.patch_size = int(cfg["patch_size"])

    def init_params(self) -> dict[str, torch.Tensor]:
        return {"patch": torch.rand((3, self.patch_size, self.patch_size), device=self.device)}

    def flatten_params(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        return params["patch"].reshape(-1)

    def unflatten_params(self, vector: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"patch": vector.reshape((3, self.patch_size, self.patch_size))}

    def render_patch(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        return params["patch"].to(self.device).clamp(0.0, 1.0)

    def regularization(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        # Keep baseline objective focused on detector suppression for ablation runs.
        return torch.tensor(0.0, device=self.device)
