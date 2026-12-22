from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Detection:
    """Single detected bounding box in pixel coordinates (x1, y1, x2, y2)."""

    bbox: Tuple[int, int, int, int]
    score: float
    label: str = "person"

    def to_dict(self) -> dict:
        return {"bbox": list(self.bbox), "score": round(self.score, 4), "label": self.label}


def compute_iou(box: Sequence[float], boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between one [x1, y1, x2, y2] box and an array of boxes (N, 4)."""
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.float32)

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_box = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_boxes = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = np.maximum(area_box + area_boxes - inter, 1e-6)
    return inter / union


def soft_nms(
    detections: Sequence[Detection],
    iou_threshold: float = 0.50,
    sigma: float = 0.50,
    score_threshold: float = 0.25,
    method: str = "gaussian",
) -> List[Detection]:
    """Apply Soft-NMS to reduce missed detections in crowded scenes.

    Unlike hard NMS (which drops overlapping boxes abruptly), Gaussian Soft-NMS
    decays overlapping box scores smoothly by exp(-(iou^2) / sigma).
    """
    if not detections:
        return []

    boxes = np.array([d.bbox for d in detections], dtype=np.float32)
    scores = np.array([d.score for d in detections], dtype=np.float32)
    labels = [d.label for d in detections]

    order = list(range(len(detections)))
    kept: List[Detection] = []

    while order:
        best_pos = max(range(len(order)), key=lambda i: scores[order[i]])
        best_idx = order.pop(best_pos)
        best_score = float(scores[best_idx])
        if best_score < score_threshold:
            break

        kept.append(
            Detection(
                bbox=tuple(int(round(v)) for v in boxes[best_idx]),
                score=best_score,
                label=labels[best_idx],
            )
        )

        if not order:
            break

        rem_boxes = boxes[order]
        ious = compute_iou(boxes[best_idx], rem_boxes)
        for pos, idx in enumerate(order):
            iou = float(ious[pos])
            if method == "gaussian":
                decay = float(np.exp(-(iou * iou) / max(sigma, 1e-6)))
            elif method == "linear":
                decay = (1.0 - iou) if iou > iou_threshold else 1.0
            else:
                decay = 0.0 if iou > iou_threshold else 1.0
            scores[idx] *= decay

        order = [idx for idx in order if scores[idx] >= score_threshold]

    return kept


class YOLODetector:
    """YOLOv8 + Soft-NMS detector wrapper.

    Supports either:
    - `yolov8n.pt` (detects `person` class=0, preserves body & context for VLM)
    - `yolov8n-face.pt` (direct face bounding boxes when checkpoint is provided)
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.50,
        sigma: float = 0.50,
        score_threshold: float = 0.25,
        mock_mode: bool = False,
    ) -> None:
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.sigma = sigma
        self.score_threshold = score_threshold
        self.mock_mode = mock_mode
        self._model = None

        if not self.mock_mode:
            try:
                from ultralytics import YOLO  # type: ignore

                self._model = YOLO(self.model_path)
            except Exception as exc:
                raise RuntimeError(
                    "Unable to initialize YOLOv8 detector. Install requirements-cv.txt "
                    f"or enable MOCK_MODE=true. Original error: {exc}"
                ) from exc

    def detect(self, image_path: str | Path) -> List[Detection]:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        if self.mock_mode or self._model is None:
            with Image.open(path) as img:
                w, h = img.size
            box = (int(w * 0.25), int(h * 0.15), int(w * 0.75), int(h * 0.85))
            return [Detection(bbox=box, score=0.92, label="person")]

        results = self._model.predict(source=str(path), conf=self.conf_threshold, verbose=False)
        raw: List[Detection] = []
        is_face_model = "face" in self.model_path.lower()

        for res in results:
            if res.boxes is None:
                continue
            names = getattr(res, "names", {})
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                label = str(names.get(cls_id, "person"))
                if not is_face_model and label != "person":
                    continue
                x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy[0].tolist())
                conf = float(box.conf[0].item())
                raw.append(Detection(bbox=(x1, y1, x2, y2), score=conf, label=label))

        return soft_nms(
            raw,
            iou_threshold=self.iou_threshold,
            sigma=self.sigma,
            score_threshold=self.score_threshold,
            method="gaussian",
        )
