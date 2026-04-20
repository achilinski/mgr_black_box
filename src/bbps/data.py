from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import ToTensor


class ImageFolderDataset:
    def __init__(self, images_dir: str, extensions: list[str]) -> None:
        self.root = Path(images_dir)
        self.extensions = {ext.lower() for ext in extensions}
        self.to_tensor = ToTensor()
        self.paths = sorted(
            p for p in self.root.iterdir() if p.is_file() and p.suffix.lower() in self.extensions
        )
        if not self.paths:
            raise FileNotFoundError(
                f"No images found in {self.root}. Supported extensions: {sorted(self.extensions)}"
            )

    def sample_batch(self, batch_size: int) -> torch.Tensor:
        batch_paths = random.choices(self.paths, k=batch_size)
        images = []
        for path in batch_paths:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                images.append(self.to_tensor(rgb))
        return torch.stack(images, dim=0)
