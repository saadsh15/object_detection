import time

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class CameraWidget(QWidget):
    """Displays the live annotated camera feed with a detection sidebar."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._paused = False
        self._last_frame_time = time.monotonic()
        self._fps = 0.0
        self._setup_ui()

    def _setup_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(12)

        # --- Camera feed label ---
        self._feed_label = QLabel("Waiting for camera…")
        self._feed_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._feed_label.setMinimumSize(800, 600)
        self._feed_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._feed_label.setStyleSheet("background-color: #1a1a1a; color: #888;")
        root.addWidget(self._feed_label, stretch=1)

        # --- Sidebar ---
        sidebar = QVBoxLayout()
        sidebar.setSpacing(8)

        self._fps_label = QLabel("FPS: —")
        self._fps_label.setStyleSheet("font-weight: bold;")
        sidebar.addWidget(self._fps_label)

        sidebar.addWidget(QLabel("Detections this frame:"))

        self._detection_list = QListWidget()
        self._detection_list.setFixedWidth(220)
        sidebar.addWidget(self._detection_list, stretch=1)

        self._pause_btn = QPushButton("Pause")
        self._pause_btn.setCheckable(True)
        self._pause_btn.clicked.connect(self._toggle_pause)
        sidebar.addWidget(self._pause_btn)

        root.addLayout(sidebar)

    def _toggle_pause(self, checked: bool) -> None:
        self._paused = checked
        self._pause_btn.setText("Resume" if checked else "Pause")

    def update_frame(self, frame: np.ndarray, detections: list[dict]) -> None:
        """Render an annotated frame and refresh the detection list."""
        if self._paused:
            return

        # Calculate FPS from frame arrival time
        now = time.monotonic()
        elapsed = now - self._last_frame_time
        if elapsed > 0:
            self._fps = 0.9 * self._fps + 0.1 * (1.0 / elapsed)
        self._last_frame_time = now
        self._fps_label.setText(f"FPS: {self._fps:.1f}")

        # Convert RGB numpy array → QPixmap and display
        h, w, ch = frame.shape
        q_img = QImage(frame.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img).scaled(
            self._feed_label.width(),
            self._feed_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._feed_label.setPixmap(pixmap)

        # Refresh sidebar detection list
        self._detection_list.clear()
        for det in detections:
            self._detection_list.addItem(
                f"{det['class_name']}  {det['confidence']:.0%}"
            )
