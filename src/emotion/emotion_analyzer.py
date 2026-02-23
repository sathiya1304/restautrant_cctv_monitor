from typing import Dict
import numpy as np
import cv2


class EmotionAnalyzer:
    def __init__(self) -> None:
        self.backend = "skip"
        self.actions = ["emotion"]

    def analyze(self, face_image: np.ndarray) -> str:
        if face_image is None or face_image.size == 0:
            return "Normal"
        try:
            from deepface import DeepFace
        except Exception:
            return "Normal"
        rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        try:
            result = DeepFace.analyze(
                img_path=rgb,
                actions=self.actions,
                detector_backend=self.backend,
                enforce_detection=False,
                prog_bar=False,
            )
        except Exception:
            return "Normal"
        if isinstance(result, list) and len(result) > 0:
            result = result[0]
        dominant = result.get("dominant_emotion")
        if not dominant:
            emotions: Dict[str, float] = result.get("emotion", {})
            dominant = max(emotions.items(), key=lambda x: x[1])[0] if emotions else "neutral"
        d = dominant.lower()
        if d == "happy":
            return "Good"
        if d in ("neutral", "surprise"):
            return "Normal"
        if d in ("sad", "angry", "fear", "disgust"):
            return "Bad"
        return "Normal"
