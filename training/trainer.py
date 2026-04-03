from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal
from ultralytics import YOLO


class TrainingThread(QThread):
    """Runs YOLOv8 fine-tuning on a background thread.

    Emits:
      progress(str)  — status messages during training
      finished(str)  — path to best.pt on success
      failed(str)    — error message on failure
    """

    progress: pyqtSignal = pyqtSignal(str)
    finished: pyqtSignal = pyqtSignal(str)
    failed: pyqtSignal = pyqtSignal(str)

    def __init__(
        self,
        base_model_path: str,
        dataset_yaml: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.base_model_path = base_model_path
        self.dataset_yaml = dataset_yaml

    def run(self) -> None:
        try:
            self.progress.emit("Loading base model weights…")
            model = YOLO(self.base_model_path)

            self.progress.emit("Starting fine-tuning (50 epochs)…")
            results = model.train(
                data=self.dataset_yaml,
                epochs=50,
                imgsz=640,
                project="models",
                name="custom",
                exist_ok=True,
                verbose=False,
            )

            best_pt = str(Path(results.save_dir) / "weights" / "best.pt")
            self.progress.emit(f"Training complete. Weights saved to {best_pt}")
            self.finished.emit(best_pt)

        except Exception as exc:
            self.failed.emit(str(exc))
