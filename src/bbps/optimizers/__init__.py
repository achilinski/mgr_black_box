from __future__ import annotations

from bbps.optimizers.base import ZOOptimizer
from bbps.optimizers.nes import NESOptimizer
from bbps.optimizers.de import DEOptimizer

def build_optimizer(cfg: dict) -> ZOOptimizer:
    name = cfg["name"]
    if name == "nes":
        return NESOptimizer(
            population=int(cfg["population"]),
            sigma=float(cfg["sigma"]),
            lr=float(cfg["lr"]),
        )
    elif name == "de":
        bounds = cfg.get("bounds", None)
        if bounds is not None:
            bounds = tuple(bounds)
        return DEOptimizer(
            population=int(cfg["population"]),
            F=float(cfg.get("F", 0.5)),
            CR=float(cfg.get("CR", 0.9)),
            bounds=bounds,
        )
    raise ValueError(f"Unsupported optimizer: {name}")
