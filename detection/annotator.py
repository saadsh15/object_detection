import cv2
import numpy as np

# BGR colours cycled by class_id index
_COLOURS: list[tuple[int, int, int]] = [
    (0, 255, 0),    # green
    (255, 100, 0),  # blue-ish
    (0, 100, 255),  # orange-ish
    (255, 0, 255),  # magenta
    (0, 255, 255),  # cyan
    (255, 255, 0),  # yellow
]


class AnnotationRenderer:
    def draw(self, frame: np.ndarray, detections: list[dict]) -> np.ndarray:
        """Draw bounding boxes and labels onto an RGB frame in-place and return it."""
        h, w = frame.shape[:2]
        for det in detections:
            x1, y1, x2, y2 = (
                int(det["bbox"][0] * w),
                int(det["bbox"][1] * h),
                int(det["bbox"][2] * w),
                int(det["bbox"][3] * h),
            )
            colour = _COLOURS[det["class_id"] % len(_COLOURS)]
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

            label = f"{det['class_name']} {det['confidence']:.2f}"
            # Draw a filled background rectangle behind the text for readability
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            cv2.rectangle(
                frame,
                (x1, y1 - text_h - baseline - 4),
                (x1 + text_w, y1),
                colour,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (x1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
            )
        return frame
