from typing import List, Tuple
import cv2
import numpy as np
import importlib
try:
    import mediapipe as mp  # type: ignore
except Exception:
    mp = None


class FaceDetector:
    def __init__(self, min_confidence: float = 0.5) -> None:
        FaceDet = None
        if mp is not None and hasattr(mp, "solutions"):
            try:
                FaceDet = mp.solutions.face_detection.FaceDetection
            except Exception:
                FaceDet = None
        if FaceDet is None:
            try:
                FaceDet = importlib.import_module("mediapipe.python.solutions.face_detection").FaceDetection
            except Exception:
                FaceDet = None
        if FaceDet is None:
            self.detector = None
            # OpenCV Haar cascade fallback
            try:
                self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            except Exception:
                self.cascade = None
        else:
            self.detector = FaceDet(model_selection=0, min_detection_confidence=min_confidence)
            self.cascade = None

    def detect(self, frame: np.ndarray, person_boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
        if frame is None or len(person_boxes) == 0:
            return []
        h, w = frame.shape[:2]
        faces: List[Tuple[int, int, int, int]] = []
        if self.detector is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            for x1, y1, x2, y2 in person_boxes:
                x1c = max(0, min(int(x1), w))
                y1c = max(0, min(int(y1), h))
                x2c = max(0, min(int(x2), w))
                y2c = max(0, min(int(y2), h))
                if x2c <= x1c or y2c <= y1c:
                    continue
                roi = rgb[y1c:y2c, x1c:x2c]
                result = self.detector.process(roi)
                if not result or not getattr(result, "detections", None):
                    continue
                rw = roi.shape[1]
                rh = roi.shape[0]
                for det in result.detections:
                    bbox = det.location_data.relative_bounding_box
                    fx1 = x1c + int(bbox.xmin * rw)
                    fy1 = y1c + int(bbox.ymin * rh)
                    fx2 = x1c + int((bbox.xmin + bbox.width) * rw)
                    fy2 = y1c + int((bbox.ymin + bbox.height) * rh)
                    fx1 = max(0, min(fx1, w))
                    fy1 = max(0, min(fy1, h))
                    fx2 = max(0, min(fx2, w))
                    fy2 = max(0, min(fy2, h))
                    faces.append((fx1, fy1, fx2, fy2))
            return faces
        if self.cascade is not None and not self.cascade.empty():
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for x1, y1, x2, y2 in person_boxes:
                x1c = max(0, min(int(x1), w))
                y1c = max(0, min(int(y1), h))
                x2c = max(0, min(int(x2), w))
                y2c = max(0, min(int(y2), h))
                if x2c <= x1c or y2c <= y1c:
                    continue
                roi = gray[y1c:y2c, x1c:x2c]
                dets = self.cascade.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
                for (fx, fy, fw, fh) in dets:
                    fx1 = x1c + int(fx)
                    fy1 = y1c + int(fy)
                    fx2 = x1c + int(fx + fw)
                    fy2 = y1c + int(fy + fh)
                    fx1 = max(0, min(fx1, w))
                    fy1 = max(0, min(fy1, h))
                    fx2 = max(0, min(fx2, w))
                    fy2 = max(0, min(fy2, h))
                    faces.append((fx1, fy1, fx2, fy2))
            return faces
        return []
