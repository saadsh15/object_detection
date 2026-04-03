import cv2
import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from database.connection import SessionLocal
from database.crud import create_custom_class, get_all_classes, save_training_image
from training.dataset_builder import build_dataset
from training.trainer import TrainingThread

_TARGET_IMAGES = 30
_MIN_IMAGES_TO_TRAIN = 20


class AddObjectWidget(QWidget):
    """UI for capturing training images and triggering custom object fine-tuning."""

    # Emitted with best.pt path when training finishes so MainWindow can hot-reload
    model_updated = pyqtSignal(str)

    def __init__(self, model_path: str, parent=None) -> None:
        super().__init__(parent)
        self._model_path = model_path
        self._current_frame: np.ndarray | None = None
        self._capture_count = 0
        self._pending_class_id: int | None = None
        self._training_thread: TrainingThread | None = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(16)

        # --- Camera preview ---
        self._preview = QLabel("Camera preview will appear here")
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview.setMinimumSize(480, 360)
        self._preview.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._preview.setStyleSheet("background-color: #1a1a1a; color: #888;")
        root.addWidget(self._preview, stretch=1)

        # --- Controls ---
        controls = QVBoxLayout()
        controls.setSpacing(10)

        controls.addWidget(QLabel("New object label:"))
        self._name_input = QLineEdit()
        self._name_input.setPlaceholderText("e.g. rubber duck")
        controls.addWidget(self._name_input)

        controls.addWidget(QLabel("Description (optional):"))
        self._desc_input = QTextEdit()
        self._desc_input.setFixedHeight(60)
        controls.addWidget(self._desc_input)

        self._capture_btn = QPushButton("Capture Frame")
        self._capture_btn.clicked.connect(self._capture_frame)
        controls.addWidget(self._capture_btn)

        self._progress_bar = QProgressBar()
        self._progress_bar.setMinimum(0)
        self._progress_bar.setMaximum(_TARGET_IMAGES)
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat(f"0 / {_TARGET_IMAGES} images")
        controls.addWidget(self._progress_bar)

        self._train_btn = QPushButton("Train Model")
        self._train_btn.setEnabled(False)
        self._train_btn.clicked.connect(self._start_training)
        controls.addWidget(self._train_btn)

        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        self._status_label.setStyleSheet("color: #666; font-style: italic;")
        controls.addWidget(self._status_label)

        controls.addStretch()
        root.addLayout(controls)

    # ------------------------------------------------------------------
    # Called by MainWindow every frame to keep the preview live
    # ------------------------------------------------------------------
    def set_frame(self, frame: np.ndarray) -> None:
        self._current_frame = frame
        h, w, ch = frame.shape
        q_img = QImage(frame.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img).scaled(
            self._preview.width(),
            self._preview.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._preview.setPixmap(pixmap)

    # ------------------------------------------------------------------
    # Capture a frame and persist it to the database
    # ------------------------------------------------------------------
    def _capture_frame(self) -> None:
        label = self._name_input.text().strip()
        if not label:
            QMessageBox.warning(self, "Missing Label", "Please enter a class name first.")
            return
        if self._current_frame is None:
            QMessageBox.warning(self, "No Frame", "Camera is not active yet.")
            return

        # On the first capture for a new label, create the DB record
        if self._pending_class_id is None:
            with SessionLocal() as db:
                desc = self._desc_input.toPlainText().strip() or None
                obj = create_custom_class(db, label, desc)
                self._pending_class_id = obj.id

        # Encode current frame as JPEG and save
        _, jpeg = cv2.imencode(".jpg", cv2.cvtColor(self._current_frame, cv2.COLOR_RGB2BGR))
        jpeg_bytes = jpeg.tobytes()

        # First 80% of captures → train split, remainder → val
        split = "train" if self._capture_count < int(_TARGET_IMAGES * 0.8) else "val"
        with SessionLocal() as db:
            save_training_image(db, self._pending_class_id, jpeg_bytes, split)

        self._capture_count += 1
        self._progress_bar.setValue(self._capture_count)
        self._progress_bar.setFormat(f"{self._capture_count} / {_TARGET_IMAGES} images")
        self._status_label.setText(f"Captured {self._capture_count} image(s).")

        if self._capture_count >= _MIN_IMAGES_TO_TRAIN:
            self._train_btn.setEnabled(True)

    # ------------------------------------------------------------------
    # Start the fine-tuning thread
    # ------------------------------------------------------------------
    def _start_training(self) -> None:
        if self._pending_class_id is None:
            return

        self._train_btn.setEnabled(False)
        self._capture_btn.setEnabled(False)
        self._status_label.setText("Building dataset from captured images…")

        with SessionLocal() as db:
            all_classes = [c.name for c in get_all_classes(db)]
            class_name = self._name_input.text().strip()

        try:
            yaml_path = build_dataset(self._pending_class_id, class_name, all_classes)
        except ValueError as exc:
            QMessageBox.critical(self, "Dataset Error", str(exc))
            self._train_btn.setEnabled(True)
            self._capture_btn.setEnabled(True)
            return

        self._training_thread = TrainingThread(self._model_path, yaml_path, self)
        self._training_thread.progress.connect(self._status_label.setText)
        self._training_thread.finished.connect(self._on_training_finished)
        self._training_thread.failed.connect(self._on_training_failed)
        self._training_thread.start()

    def _on_training_finished(self, best_pt_path: str) -> None:
        self._status_label.setText(f"Done! New model: {best_pt_path}")
        QMessageBox.information(
            self,
            "Training Complete",
            f"Custom model trained successfully.\nWeights: {best_pt_path}",
        )
        self.model_updated.emit(best_pt_path)
        self._reset_state()

    def _on_training_failed(self, error: str) -> None:
        self._status_label.setText(f"Training failed: {error}")
        QMessageBox.critical(self, "Training Failed", error)
        self._train_btn.setEnabled(True)
        self._capture_btn.setEnabled(True)

    def _reset_state(self) -> None:
        self._capture_count = 0
        self._pending_class_id = None
        self._name_input.clear()
        self._desc_input.clear()
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat(f"0 / {_TARGET_IMAGES} images")
        self._train_btn.setEnabled(False)
        self._capture_btn.setEnabled(True)
