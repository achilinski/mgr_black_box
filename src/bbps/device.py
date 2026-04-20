from __future__ import annotations

import torch


def resolve_torch_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def resolve_ultralytics_device(device_name: str) -> str:
    if device_name == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if device_name.startswith("cuda"):
        return "0"
    return "cpu"
