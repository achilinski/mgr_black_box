from __future__ import annotations

from bbps.optimizers.base import ZOOptimizer
from bbps.optimizers.nes import NESOptimizer


def build_optimizer(cfg: dict) -> ZOOptimizer:
    name = cfg["name"]
    if name == "nes":
        return NESOptimizer(
            population=int(cfg["population"]),
            sigma=float(cfg["sigma"]),
            lr=float(cfg["lr"]),
        )
    raise ValueError(f"Unsupported optimizer: {name}")
