from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from bbps.train import run_training, set_seed


def _make_round_config(base_cfg: dict, detector_cfg: dict, run_suffix: str) -> dict:
    cfg = deepcopy(base_cfg)
    cfg["detector"] = deepcopy(detector_cfg)
    cfg["run"]["output_root"] = str(Path(base_cfg["run"]["output_root"]) / run_suffix)
    return cfg


def run_coevolution(cfg: dict) -> list[Path]:
    """
    Co-evolution workflow:
    1) Train patch vs base detector
    2) Swap to hardened detector config and retrain patch (V2)
    """
    set_seed(int(cfg["seed"]))
    rounds = int(cfg["coevolution"].get("rounds", 2))
    if rounds < 2:
        rounds = 2

    outputs: list[Path] = []
    detector_cfg = deepcopy(cfg["detector"])
    hardened_cfg = deepcopy(cfg["coevolution"]["hardened_detector"])

    # Round 1: against original detector
    round1_cfg = _make_round_config(cfg, detector_cfg, "coevolution_round1")
    outputs.append(run_training(round1_cfg))

    # Round >=2: against hardened detector setting
    for idx in range(2, rounds + 1):
        round_cfg = _make_round_config(cfg, hardened_cfg, f"coevolution_round{idx}")
        outputs.append(run_training(round_cfg))

    return outputs
