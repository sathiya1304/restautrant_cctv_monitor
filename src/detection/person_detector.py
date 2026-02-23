from typing import List, Tuple
import os
from pathlib import Path
import cv2
import numpy as np
# Ensure Ultralytics settings directory is writable
_cfg_dir = Path(__file__).resolve().parent.parent / ".ultralytics"
try:
    _cfg_dir.mkdir(parents=True, exist_ok=True)
except Exception:
    pass
os.environ.setdefault("YOLO_CONFIG_DIR", str(_cfg_dir))
from ultralytics import YOLO


class PersonDetector:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.35,
        img_size: int = 640,
        tracker_cfg: str = "bytetrack.yaml",
    ) -> None:
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.classes = [0]
        self.img_size = max(320, min(int(img_size), 1280))
        self.tracker_cfg = tracker_cfg

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        if frame is None or frame.size == 0:
            return []
        h, w = frame.shape[:2]
        results = self.model(
            frame,
            imgsz=self.img_size,
            conf=self.confidence,
            device="cpu",
            half=False,
            classes=self.classes,
            stream=False,
            max_det=100,
            verbose=False,
        )
        boxes: List[Tuple[int, int, int, int]] = []
        for r in results:
            b = getattr(r, "boxes", None)
            if b is None or len(b) == 0:
                continue
            xyxy = b.xyxy
            conf = b.conf
            cls = b.cls
            for i in range(len(xyxy)):
                if conf is not None and float(conf[i]) < self.confidence:
                    continue
                if cls is not None and int(cls[i]) != 0:
                    continue
                x1, y1, x2, y2 = map(int, xyxy[i].tolist())
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w - 1))
                y2 = max(0, min(y2, h - 1))
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes.append((x1, y1, x2, y2))
        return boxes

    def detect_tracks(self, frame: np.ndarray) -> List[Tuple[int, Tuple[int, int, int, int]]]:
        if frame is None or frame.size == 0:
            return []
        h, w = frame.shape[:2]
        try:
            results = self.model.track(
                frame,
                imgsz=self.img_size,
                conf=self.confidence,
                iou=0.45,
                device="cpu",
                half=False,
                classes=self.classes,
                stream=False,
                max_det=100,
                persist=True,
                tracker=self.tracker_cfg,
                verbose=False,
            )
        except Exception:
            boxes = self.detect(frame)
            return [(-1, b) for b in boxes]

        out: List[Tuple[int, Tuple[int, int, int, int]]] = []
        for r in results:
            b = getattr(r, "boxes", None)
            if b is None or len(b) == 0:
                continue
            xyxy = b.xyxy
            conf = b.conf
            cls = b.cls
            ids = getattr(b, "id", None)
            for i in range(len(xyxy)):
                if conf is not None and float(conf[i]) < self.confidence:
                    continue
                if cls is not None and int(cls[i]) != 0:
                    continue
                x1, y1, x2, y2 = map(int, xyxy[i].tolist())
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w - 1))
                y2 = max(0, min(y2, h - 1))
                if x2 <= x1 or y2 <= y1:
                    continue
                det_id = -1
                try:
                    if ids is not None and len(ids) > i and ids[i] is not None:
                        det_id = int(float(ids[i]))
                except Exception:
                    det_id = -1
                out.append((det_id, (x1, y1, x2, y2)))
        return out
