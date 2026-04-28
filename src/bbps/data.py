from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms import ToTensor


class ImageFolderDataset:
    def __init__(
        self,
        images_dir: str,
        extensions: list[str],
        target_size: int | None = None,
    ) -> None:
        self.root = Path(images_dir)
        self.extensions = {ext.lower() for ext in extensions}
        self.to_tensor = ToTensor()
        self.target_size = int(target_size) if target_size else None
        self.paths = sorted(
            p for p in self.root.iterdir() if p.is_file() and p.suffix.lower() in self.extensions
        )
        if not self.paths:
            raise FileNotFoundError(
                f"No images found in {self.root}. Supported extensions: {sorted(self.extensions)}"
            )

    def _normalize_size(self, image: Image.Image) -> Image.Image:
        if self.target_size is None:
            return image
        # Keep aspect ratio and pad to a fixed square so batch stacking always works.
        return ImageOps.pad(
            image,
            (self.target_size, self.target_size),
            method=Image.Resampling.BICUBIC,
            color=(114, 114, 114),
            centering=(0.5, 0.5),
        )

    def load_batch(self, batch_paths: list[Path]) -> torch.Tensor:
        images = []
        for path in batch_paths:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                rgb = self._normalize_size(rgb)
                images.append(self.to_tensor(rgb))
        return torch.stack(images, dim=0)

    def sample_batch(self, batch_size: int) -> torch.Tensor:
        batch_paths = random.choices(self.paths, k=batch_size)
        return self.load_batch(batch_paths)
