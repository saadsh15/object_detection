import numpy as np
from ultralytics import YOLO


class DetectorService:
    def __init__(self, model_path: str, confidence: float) -> None:
        # YOLO downloads yolov8n.pt automatically on first run if not present
        self.model = YOLO(model_path)
        self.confidence = confidence

    def predict(self, frame: np.ndarray) -> list[dict]:
        """Run inference on an RGB frame and return a list of detection dicts.

        Each dict: {class_id, class_name, confidence, bbox: [x1,y1,x2,y2]}
        bbox values are normalised 0–1 relative to frame dimensions.
        """
        results = self.model.predict(frame, conf=self.confidence, verbose=False)
        detections = []
        for box in results[0].boxes:
            detections.append(
                {
                    "class_id": int(box.cls[0]),
                    "class_name": self.model.names[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxyn[0].tolist(),  # [x1, y1, x2, y2] normalised
                }
            )
        return detections

    def reload(self, new_model_path: str) -> None:
        """Hot-swap the model weights without restarting the application."""
        self.model = YOLO(new_model_path)
