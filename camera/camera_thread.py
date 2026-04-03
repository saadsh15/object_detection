import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal


class CameraThread(QThread):
    """Reads frames from the webcam on a background thread and emits them as signals.

    Converts BGR (OpenCV default) to RGB before emitting so consumers
    don't need to handle colour-space conversion themselves.
    """

    frame_ready: pyqtSignal = pyqtSignal(np.ndarray)
    error: pyqtSignal = pyqtSignal(str)

    def __init__(self, camera_index: int, parent=None) -> None:
        super().__init__(parent)
        self.camera_index = camera_index
        self._running = False

    def run(self) -> None:
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error.emit(f"Cannot open camera at index {self.camera_index}")
            return

        self._running = True
        while self._running:
            ret, frame = cap.read()
            if not ret:
                continue
            # Convert BGR → RGB for consistent downstream handling
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.frame_ready.emit(frame_rgb)

        cap.release()

    def stop(self) -> None:
        """Signal the run loop to exit and block until the thread finishes."""
        self._running = False
        self.wait()
