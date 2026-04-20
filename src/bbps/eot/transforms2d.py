from __future__ import annotations

import torch
import torch.nn.functional as F


def _random_affine(images: torch.Tensor, max_rotate_deg: float, max_translate: float, scale_jitter: float) -> torch.Tensor:
    bsz, _, h, w = images.shape
    device = images.device
    angles = (torch.rand((bsz,), device=device) * 2.0 - 1.0) * max_rotate_deg
    trans_x = (torch.rand((bsz,), device=device) * 2.0 - 1.0) * max_translate
    trans_y = (torch.rand((bsz,), device=device) * 2.0 - 1.0) * max_translate
    scales = 1.0 + (torch.rand((bsz,), device=device) * 2.0 - 1.0) * scale_jitter

    theta = torch.zeros((bsz, 2, 3), device=device, dtype=images.dtype)
    rad = angles * torch.pi / 180.0
    cos = torch.cos(rad) * scales
    sin = torch.sin(rad) * scales
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    theta[:, 0, 2] = trans_x
    theta[:, 1, 2] = trans_y

    grid = F.affine_grid(theta, images.size(), align_corners=False)
    return F.grid_sample(images, grid, align_corners=False, padding_mode="border")


def apply_eot2d_batch(images: torch.Tensor, cfg: dict) -> torch.Tensor:
    if not bool(cfg.get("enabled", True)):
        return images

    out = images
    out = _random_affine(
        out,
        max_rotate_deg=float(cfg.get("max_rotate_deg", 12.0)),
        max_translate=float(cfg.get("max_translate", 0.08)),
        scale_jitter=float(cfg.get("scale_jitter", 0.1)),
    )

    # Brightness / contrast
    bsz = out.shape[0]
    device = out.device
    contrast = 1.0 + (torch.rand((bsz, 1, 1, 1), device=device) * 2.0 - 1.0) * float(cfg.get("contrast_jitter", 0.2))
    brightness = (torch.rand((bsz, 1, 1, 1), device=device) * 2.0 - 1.0) * float(cfg.get("brightness_jitter", 0.1))
    out = out * contrast + brightness

    # Blur
    if bool(cfg.get("blur_enabled", True)):
        out = F.avg_pool2d(out, kernel_size=3, stride=1, padding=1)

    # Noise
    noise_std = float(cfg.get("noise_std", 0.02))
    if noise_std > 0.0:
        out = out + torch.randn_like(out) * noise_std

    return out.clamp(0.0, 1.0)
