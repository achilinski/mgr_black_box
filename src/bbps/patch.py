from __future__ import annotations

import random

import torch
import torch.nn.functional as F


def init_patch(patch_size: int, device: torch.device) -> torch.Tensor:
    return torch.rand((3, patch_size, patch_size), device=device)


def apply_patch_batch(
    images: torch.Tensor,
    patch: torch.Tensor,
    patch_scale: float,
    random_location: bool,
) -> torch.Tensor:
    """Apply one patch to each image in batch (overwrite mode)."""
    patched = images.clone()
    bsz, _, h, w = images.shape
    target_size = max(8, int(min(h, w) * patch_scale))
    patch_resized = F.interpolate(
        patch.unsqueeze(0), size=(target_size, target_size), mode="bilinear", align_corners=False
    )[0]

    for i in range(bsz):
        if random_location:
            top = random.randint(0, max(0, h - target_size))
            left = random.randint(0, max(0, w - target_size))
        else:
            top = max(0, (h - target_size) // 2)
            left = max(0, (w - target_size) // 2)
        patched[i, :, top : top + target_size, left : left + target_size] = patch_resized

    return patched.clamp(0.0, 1.0)
