from __future__ import annotations

from bbps.generators.base import GeneratorAdapter
from bbps.generators.pixel_patch import PixelPatchGenerator
from bbps.generators.sd15_diffusers import Sd15DiffusersGenerator
from bbps.generators.low_res_pixel_patch import LowResPixelPatchGenerator

def build_generator(cfg: dict) -> GeneratorAdapter:
    backend = cfg["backend"]
    if backend == "sd15_diffusers":
        return Sd15DiffusersGenerator(cfg)
    if backend == "pixel_patch":
        return PixelPatchGenerator(cfg)
    if backend == "low_res_pixel_patch":
        return LowResPixelPatchGenerator(cfg)
    raise ValueError(f"Unsupported generator backend: {backend}")
