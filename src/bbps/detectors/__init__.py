from __future__ import annotations

from bbps.detectors.base import DetectorAdapter
from bbps.detectors.ultralytics_rtdetr import UltralyticsRTDetrDetector
from bbps.detectors.ultralytics_yolo import UltralyticsYoloDetector


def build_detector(cfg: dict) -> DetectorAdapter:
    backend = cfg["backend"]
    if backend == "ultralytics_yolo":
        return UltralyticsYoloDetector(
            model_name=cfg["model"],
            class_id=int(cfg["class_id"]),
            conf_threshold=float(cfg["conf_threshold"]),
            imgsz=int(cfg["imgsz"]),
            device_name=str(cfg["device"]),
        )
    if backend == "ultralytics_rtdetr":
        return UltralyticsRTDetrDetector(
            model_name=cfg["model"],
            class_id=int(cfg["class_id"]),
            conf_threshold=float(cfg["conf_threshold"]),
            imgsz=int(cfg["imgsz"]),
            device_name=str(cfg["device"]),
        )
    raise ValueError(f"Unsupported detector backend: {backend}")
