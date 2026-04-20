from __future__ import annotations

from bbps.generators.base import GeneratorAdapter
from bbps.generators.sd15_diffusers import Sd15DiffusersGenerator


def build_generator(cfg: dict) -> GeneratorAdapter:
    backend = cfg["backend"]
    if backend == "sd15_diffusers":
        return Sd15DiffusersGenerator(cfg)
    raise ValueError(f"Unsupported generator backend: {backend}")
