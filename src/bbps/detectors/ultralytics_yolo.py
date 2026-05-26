from __future__ import annotations

import numpy as np
import torch

from bbps.detectors.base import DetectorAdapter
from bbps.device import resolve_ultralytics_device


class UltralyticsYoloDetector(DetectorAdapter):
    def __init__(
        self,
        model_name: str,
        class_id: int,
        conf_threshold: float,
        imgsz: int,
        device_name: str,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required. Install dependencies with `pip install -r requirements.txt`."
            ) from exc

        self.model = YOLO(model_name)
        self.class_id = class_id
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.device = resolve_ultralytics_device(device_name)

    def _predict_results(self, images: torch.Tensor):
        # Ultralytics expects HWC uint8 arrays or file paths.
        np_images: list[np.ndarray] = []
        for img in images:
            np_img = (img.detach().cpu().permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
            np_images.append(np_img)
        return self.model.predict(
            source=np_images,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            verbose=False,
            device=self.device,
        )

    def score_batch(self, images: torch.Tensor) -> torch.Tensor:
        results = self._predict_results(images)

        scores: list[float] = []
        for result in results:
            if result.boxes is None or result.boxes.cls is None or result.boxes.conf is None:
                scores.append(0.0)
                continue

            cls = result.boxes.cls.detach().cpu().numpy()
            conf = result.boxes.conf.detach().cpu().numpy()
            cls_mask = cls == float(self.class_id)
            if cls_mask.any():
                scores.append(float(conf[cls_mask].max()))
            else:
                scores.append(0.0)

        return torch.tensor(scores, dtype=torch.float32)

    def target_boxes_batch(self, images: torch.Tensor) -> list[tuple[int, int, int, int] | None]:
        results = self._predict_results(images)
        out: list[tuple[int, int, int, int] | None] = []
        for result in results:
            if (
                result.boxes is None
                or result.boxes.cls is None
                or result.boxes.conf is None
                or result.boxes.xyxy is None
            ):
                out.append(None)
                continue

            cls = result.boxes.cls.detach().cpu().numpy()
            conf = result.boxes.conf.detach().cpu().numpy()
            xyxy = result.boxes.xyxy.detach().cpu().numpy()
            cls_mask = cls == float(self.class_id)
            if not cls_mask.any():
                out.append(None)
                continue

            valid_idx = np.where(cls_mask)[0]
            best_local = int(valid_idx[int(np.argmax(conf[valid_idx]))])
            x1, y1, x2, y2 = xyxy[best_local]
            out.append((int(x1), int(y1), int(x2), int(y2)))
        return out
