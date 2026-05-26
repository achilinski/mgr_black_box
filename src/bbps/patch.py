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
    placement_mode: str = "random",
    target_boxes: list[tuple[int, int, int, int] | None] | None = None,
) -> torch.Tensor:
    """Apply one patch to each image in batch (overwrite mode)."""
    patched = images.clone()
    bsz, _, h, w = images.shape
    target_size = max(8, int(min(h, w) * patch_scale))
    patch_resized = F.interpolate(
        patch.unsqueeze(0), size=(target_size, target_size), mode="bilinear", align_corners=False
    )[0]

    for i in range(bsz):
        if placement_mode == "target_box" and target_boxes is not None and i < len(target_boxes):
            box = target_boxes[i]
            if box is not None:
                x1, y1, x2, y2 = box
                cx = max(0, min(w - 1, (x1 + x2) // 2))
                cy = max(0, min(h - 1, (y1 + y2) // 2))
                top = max(0, min(h - target_size, cy - target_size // 2))
                left = max(0, min(w - target_size, cx - target_size // 2))
            else:
                # Fallback to centered placement when target is not detected.
                top = max(0, (h - target_size) // 2)
                left = max(0, (w - target_size) // 2)
        elif placement_mode == "center" or not random_location:
            top = max(0, (h - target_size) // 2)
            left = max(0, (w - target_size) // 2)
        else:
            top = random.randint(0, max(0, h - target_size))
            left = random.randint(0, max(0, w - target_size))
        patched[i, :, top : top + target_size, left : left + target_size] = patch_resized

    return patched.clamp(0.0, 1.0)
