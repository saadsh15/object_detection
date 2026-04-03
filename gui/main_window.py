import numpy as np
from PyQt6.QtWidgets import QMainWindow, QMessageBox, QTabWidget

from camera.camera_thread import CameraThread
from config import settings
from database.connection import SessionLocal
from database.crud import close_session, create_session
from detection.annotator import AnnotationRenderer
from detection.detector import DetectorService
from detection.logger import DetectionLoggerService
from gui.add_object_widget import AddObjectWidget
from gui.camera_widget import CameraWidget
from gui.history_widget import HistoryWidget


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        # --- Services ---
        self._detector = DetectorService(settings.model_path, settings.detection_confidence)
        self._annotator = AnnotationRenderer()

        # Open a detection session in the DB
        with SessionLocal() as db:
            self._db_session = create_session(db, settings.model_path)
        self._session_id = self._db_session.id

        self._logger = DetectionLoggerService(
            self._session_id, settings.log_interval_seconds
        )

        # --- Widgets ---
        self._tabs = QTabWidget()
        self._camera_widget = CameraWidget()
        self._history_widget = HistoryWidget()
        self._add_object_widget = AddObjectWidget(settings.model_path)

        self._tabs.addTab(self._camera_widget, "Live Detection")
        self._tabs.addTab(self._history_widget, "History")
        self._tabs.addTab(self._add_object_widget, "Add Object")
        self.setCentralWidget(self._tabs)

        # Refresh history table whenever the user switches to that tab
        self._tabs.currentChanged.connect(self._on_tab_changed)

        # Wire custom model signal so AddObjectWidget can trigger hot-reload
        self._add_object_widget.model_updated.connect(self._on_model_updated)

        # --- Camera thread ---
        self._camera_thread = CameraThread(settings.camera_index)
        self._camera_thread.frame_ready.connect(self._on_frame)
        self._camera_thread.error.connect(self._on_camera_error)
        self._camera_thread.start()

    # ------------------------------------------------------------------
    # Frame pipeline: detect → annotate → display → log
    # ------------------------------------------------------------------
    def _on_frame(self, frame: np.ndarray) -> None:
        detections = self._detector.predict(frame)

        # Annotate a copy so the raw frame is still available for capture
        annotated = self._annotator.draw(frame.copy(), detections)

        self._camera_widget.update_frame(annotated, detections)
        self._add_object_widget.set_frame(frame)
        self._logger.push(detections)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------
    def _on_tab_changed(self, index: int) -> None:
        if self._tabs.widget(index) is self._history_widget:
            self._history_widget._load_data()

    def _on_camera_error(self, message: str) -> None:
        QMessageBox.critical(self, "Camera Error", message)

    def _on_model_updated(self, best_pt_path: str) -> None:
        """Hot-reload detector with newly trained weights."""
        self._detector.reload(best_pt_path)
        self._add_object_widget._model_path = best_pt_path

    # ------------------------------------------------------------------
    # Clean shutdown
    # ------------------------------------------------------------------
    def closeEvent(self, event) -> None:
        self._camera_thread.stop()
        self._logger.flush_final()
        with SessionLocal() as db:
            close_session(db, self._session_id)
        super().closeEvent(event)
