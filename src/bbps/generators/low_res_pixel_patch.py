from __future__ import annotations

import torch
import torch.nn.functional as F

from bbps.device import resolve_torch_device
from bbps.generators.base import GeneratorAdapter

class LowResPixelPatchGenerator(GeneratorAdapter):
    """
    Low-resolution pixel-space patch generator.
    Optimizes a smaller patch (e.g., 32x32) and upsamples it to the target patch size.
    This acts as a dimensionality reduction strategy for black-box optimizers like DE.
    """

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.device = resolve_torch_device(str(cfg["device"]))
        self.patch_size = int(cfg["patch_size"])
        self.opt_size = int(cfg.get("opt_size", 32))

    def init_params(self) -> dict[str, torch.Tensor]:
        return {"patch": torch.rand((3, self.opt_size, self.opt_size), device=self.device)}

    def flatten_params(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        return params["patch"].reshape(-1)

    def unflatten_params(self, vector: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"patch": vector.reshape((3, self.opt_size, self.opt_size))}

    def render_patch(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        patch = params["patch"].to(self.device).clamp(0.0, 1.0)
        # Upsample to target patch size
        patch = F.interpolate(patch.unsqueeze(0), size=(self.patch_size, self.patch_size), mode="bilinear", align_corners=False).squeeze(0)
        return patch

    def regularization(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        # Total variation loss to encourage smooth patches
        patch = params["patch"]
        tv_h = torch.mean(torch.abs(patch[:, 1:, :] - patch[:, :-1, :]))
        tv_w = torch.mean(torch.abs(patch[:, :, 1:] - patch[:, :, :-1]))
        return tv_h + tv_w
