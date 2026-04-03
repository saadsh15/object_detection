# Architectural Blueprint: Object Detection & Recognition System

## 1. Executive Summary

A Python desktop application that performs real-time object detection and recognition using the device webcam. Built on YOLOv8 (pre-trained on COCO 80 classes) with a PyQt6 native GUI, OpenCV for camera handling, and PostgreSQL for persistent storage of detection logs, sessions, and custom object classes. The user can view a live annotated camera feed, browse detection history, and extend the system with custom objects by capturing training images directly through the camera and triggering a YOLOv8 fine-tuning pipeline — all without leaving the application.

**Primary User Flow:**
1. Launch app → camera feed starts with live YOLOv8 detection overlaid.
2. Detected objects are logged to PostgreSQL in real time.
3. User can open the "Database" tab to browse history or manage custom classes.
4. To add a new object: switch to "Add Object" tab → enter a label → capture ~30 photos via the camera → click "Train" → new model weights are saved and hot-loaded.

**Tech Stack:** Python 3.11 · YOLOv8 (Ultralytics) · PyQt6 · OpenCV · PostgreSQL 16 · SQLAlchemy 2 · Alembic · psycopg2-binary

---

## 2. Dependency Matrix

- **Runtime:** Python 3.11.x
- **Database:** PostgreSQL 16 (local install or Docker)
- **ORM & Migrations:** SQLAlchemy 2.0.36, Alembic 1.13.3

### Python Packages (`requirements.txt`)

| Package | Version | Purpose in This Project |
|---|---|---|
| `ultralytics` | `8.3.0` | YOLOv8 model loading, inference, and custom fine-tuning pipeline |
| `torch` | `2.4.1` | PyTorch backend required by Ultralytics; CPU build unless CUDA available |
| `torchvision` | `0.19.1` | Required by Ultralytics for image augmentation during training |
| `opencv-python` | `4.10.0.84` | Webcam capture (`VideoCapture`), frame decoding, and BGR→RGB conversion |
| `PyQt6` | `6.7.0` | Desktop GUI framework: windows, widgets, signals/slots, threading |
| `PyQt6-Qt6` | `6.7.0` | Qt6 runtime bundled with PyQt6 |
| `SQLAlchemy` | `2.0.36` | ORM for defining models and executing queries against PostgreSQL |
| `alembic` | `1.13.3` | Database migration management (schema versioning) |
| `psycopg2-binary` | `2.9.9` | PostgreSQL driver used by SQLAlchemy |
| `numpy` | `1.26.4` | Array manipulation for frame data between OpenCV and PyTorch |
| `Pillow` | `10.4.0` | Converting numpy frames to QImage/QPixmap for PyQt6 display |
| `python-dotenv` | `1.0.1` | Loading `DATABASE_URL` and config from `.env` file |
| `pyyaml` | `6.0.2` | Writing YOLOv8 dataset YAML config files for custom training |

### Dev Dependencies

| Tool | Version | Purpose |
|---|---|---|
| `pytest` | `8.3.3` | Unit and integration tests |
| `pytest-qt` | `4.4.0` | PyQt6 widget testing |
| `black` | `24.8.0` | Code formatting |
| `ruff` | `0.6.9` | Linting |

---

## 3. Data Models & Schemas

### PostgreSQL Tables (defined via SQLAlchemy ORM in `database/models.py`)

```sql
-- Stores every unique object class (both COCO built-ins and custom ones)
CREATE TABLE object_classes (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(100) NOT NULL UNIQUE,
    source      VARCHAR(20) NOT NULL DEFAULT 'coco',  -- 'coco' | 'custom'
    description TEXT,
    created_at  TIMESTAMP NOT NULL DEFAULT NOW()
);

-- Stores every individual detection event
CREATE TABLE detections (
    id              SERIAL PRIMARY KEY,
    session_id      INTEGER NOT NULL REFERENCES detection_sessions(id) ON DELETE CASCADE,
    class_id        INTEGER NOT NULL REFERENCES object_classes(id),
    confidence      FLOAT NOT NULL,
    bbox_x1         FLOAT NOT NULL,   -- normalised 0-1
    bbox_y1         FLOAT NOT NULL,
    bbox_x2         FLOAT NOT NULL,
    bbox_y2         FLOAT NOT NULL,
    frame_snapshot  BYTEA,            -- optional JPEG thumbnail of the detection
    detected_at     TIMESTAMP NOT NULL DEFAULT NOW()
);

-- Groups detections by app session (one row per app launch)
CREATE TABLE detection_sessions (
    id          SERIAL PRIMARY KEY,
    started_at  TIMESTAMP NOT NULL DEFAULT NOW(),
    ended_at    TIMESTAMP,
    model_path  VARCHAR(255) NOT NULL  -- path to weights used in this session
);

-- Stores captured images used to train custom objects
CREATE TABLE training_images (
    id          SERIAL PRIMARY KEY,
    class_id    INTEGER NOT NULL REFERENCES object_classes(id) ON DELETE CASCADE,
    image_data  BYTEA NOT NULL,        -- raw JPEG bytes
    split       VARCHAR(10) NOT NULL DEFAULT 'train',  -- 'train' | 'val'
    captured_at TIMESTAMP NOT NULL DEFAULT NOW()
);
```

### SQLAlchemy Models (Python representation)

```python
# Each table above maps 1:1 to a SQLAlchemy DeclarativeBase class.
# ObjectClass, DetectionSession, Detection, TrainingImage
# Relationships: DetectionSession.detections (one-to-many), ObjectClass.detections (one-to-many)
```

---

## 4. System Architecture & Flow

### Real-Time Detection Flow
```
Webcam (OpenCV VideoCapture)
  → CameraThread (QThread) reads frame at ~30 FPS
  → Frame passed to DetectorService.predict(frame)
      → YOLOv8 model.predict(frame, conf=0.5)
      → Returns list of Detection results (class_id, confidence, bbox)
  → Results emitted via Qt signal to MainWindow
  → AnnotationRenderer draws bounding boxes + labels onto frame
  → QLabel in CameraWidget displays the annotated QPixmap
  → DetectionLoggerService batches results and writes to PostgreSQL
      → Inserts into `detections` table every 1 second (not every frame)
```

### Custom Object Addition Flow
```
User types label in AddObjectTab → clicks "Start Capture"
  → CameraThread still running; a capture flag is set
  → Every click of "Capture Frame" saves current frame to `training_images` table (JPEG bytes)
  → After ≥20 images captured, "Train Model" button enables
  → TrainingService.run():
      1. Loads all images for this class_id from DB → writes to disk at /tmp/yolo_dataset/
      2. Writes dataset.yaml with class names, train/val paths
      3. Calls: model.train(data='dataset.yaml', epochs=50, imgsz=640, project='models/', name='custom_v1')
      4. On completion, saves best.pt path to config
  → AppController hot-reloads DetectorService with new weights
  → InsertS new row into `object_classes` with source='custom'
```

### Database Query Flow (History Tab)
```
User opens History tab
  → HistoryWidget.__init__ calls DatabaseService.get_recent_detections(limit=100)
  → SQLAlchemy query: session.query(Detection).join(ObjectClass).order_by(detected_at.desc()).limit(100)
  → Results rendered in QTableWidget (timestamp | class | confidence | session)
```

---

## 5. Directory Structure

```
obj_detection/
├── .env                          # DATABASE_URL, MODEL_PATH, CAMERA_INDEX
├── requirements.txt
├── alembic.ini                   # Alembic config pointing to DATABASE_URL
├── main.py                       # Entry point: creates QApplication, shows MainWindow
│
├── config.py                     # Loads .env, exposes Settings dataclass
│
├── database/
│   ├── __init__.py
│   ├── models.py                 # SQLAlchemy ORM models (ObjectClass, Detection, etc.)
│   ├── connection.py             # Engine creation, SessionLocal factory
│   ├── crud.py                   # All DB read/write functions (no raw SQL outside here)
│   └── migrations/               # Alembic auto-generated migration scripts
│       ├── env.py
│       └── versions/
│           └── 0001_initial_schema.py
│
├── detection/
│   ├── __init__.py
│   ├── detector.py               # DetectorService: wraps YOLO model, exposes predict()
│   ├── annotator.py              # AnnotationRenderer: draws boxes/labels on numpy frame
│   └── logger.py                 # DetectionLoggerService: batches + writes to DB
│
├── camera/
│   ├── __init__.py
│   └── camera_thread.py          # CameraThread(QThread): reads webcam, emits frame signal
│
├── training/
│   ├── __init__.py
│   ├── dataset_builder.py        # Loads images from DB, writes YOLO dataset to /tmp/
│   └── trainer.py                # TrainingService: orchestrates YOLO fine-tuning
│
├── gui/
│   ├── __init__.py
│   ├── main_window.py            # MainWindow(QMainWindow): hosts tab widget
│   ├── camera_widget.py          # CameraWidget: QLabel feed + detection stats sidebar
│   ├── history_widget.py         # HistoryWidget: QTableWidget of past detections
│   └── add_object_widget.py      # AddObjectWidget: capture UI + training trigger
│
└── models/                       # Saved YOLO weight files
    └── yolov8n.pt                # Downloaded on first run by Ultralytics
```

---

## 6. Step-by-Step Implementation Guide

### Phase 1: Environment & Database Setup

1. Ensure Python 3.11 is installed: `python3.11 --version`

2. Create and activate a virtual environment:
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate   # Linux/macOS
   # .venv\Scripts\activate    # Windows
   ```

3. Install PostgreSQL 16. On Ubuntu/Debian:
   ```bash
   sudo apt install postgresql-16 postgresql-client-16
   sudo systemctl start postgresql
   ```
   On Arch Linux:
   ```bash
   sudo pacman -S postgresql
   sudo -u postgres initdb -D /var/lib/postgres/data
   sudo systemctl start postgresql
   ```

4. Create the database and user:
   ```bash
   sudo -u postgres psql -c "CREATE USER objdet_user WITH PASSWORD 'objdet_pass';"
   sudo -u postgres psql -c "CREATE DATABASE objdet_db OWNER objdet_user;"
   ```

5. Create `.env` in the project root:
   ```env
   DATABASE_URL=postgresql+psycopg2://objdet_user:objdet_pass@localhost:5432/objdet_db
   MODEL_PATH=models/yolov8n.pt
   CAMERA_INDEX=0
   DETECTION_CONFIDENCE=0.5
   LOG_INTERVAL_SECONDS=1
   ```

6. Create `requirements.txt` with exact versions from the Dependency Matrix above.

7. Install all dependencies:
   ```bash
   pip install -r requirements.txt
   ```

8. Initialise Alembic:
   ```bash
   alembic init database/migrations
   ```
   Then edit `alembic.ini`: set `sqlalchemy.url = ` (leave blank).
   Edit `database/migrations/env.py`: load `DATABASE_URL` from `.env` via `python-dotenv`, set `config.set_main_option("sqlalchemy.url", os.environ["DATABASE_URL"])`, and import `Base` from `database.models` as the `target_metadata`.

9. Create the first migration and apply it:
   ```bash
   alembic revision --autogenerate -m "initial_schema"
   alembic upgrade head
   ```

10. Seed the `object_classes` table with all 80 COCO class names. Create and run `scripts/seed_coco_classes.py`:
    ```python
    # COCO_CLASSES list of 80 names → insert each with source='coco'
    # Use SQLAlchemy SessionLocal from database/connection.py
    ```

---

### Phase 2: Core Services (Detection & Database)

1. **Create `config.py`:**
   ```python
   from dataclasses import dataclass
   from dotenv import load_dotenv
   import os
   load_dotenv()

   @dataclass
   class Settings:
       database_url: str = os.environ["DATABASE_URL"]
       model_path: str = os.getenv("MODEL_PATH", "models/yolov8n.pt")
       camera_index: int = int(os.getenv("CAMERA_INDEX", 0))
       detection_confidence: float = float(os.getenv("DETECTION_CONFIDENCE", 0.5))
       log_interval_seconds: int = int(os.getenv("LOG_INTERVAL_SECONDS", 1))

   settings = Settings()
   ```

2. **Create `database/connection.py`:**
   ```python
   from sqlalchemy import create_engine
   from sqlalchemy.orm import sessionmaker
   from config import settings

   engine = create_engine(settings.database_url, pool_pre_ping=True)
   SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

   def get_session():
       db = SessionLocal()
       try:
           yield db
       finally:
           db.close()
   ```

3. **Create `database/models.py`:** Define four SQLAlchemy `DeclarativeBase` classes — `ObjectClass`, `DetectionSession`, `Detection`, `TrainingImage` — matching the schema in Section 3 exactly. Add `relationship()` links: `DetectionSession.detections`, `ObjectClass.detections`, `ObjectClass.training_images`.

4. **Create `database/crud.py`** with these functions (each accepts a `db: Session` parameter):
   - `create_session(model_path: str) -> DetectionSession`
   - `close_session(db, session_id: int)`
   - `log_detections(db, session_id, detections: list[dict])` — bulk insert
   - `get_recent_detections(db, limit=100) -> list[Detection]`
   - `get_all_classes(db) -> list[ObjectClass]`
   - `create_custom_class(db, name: str, description: str) -> ObjectClass`
   - `save_training_image(db, class_id: int, jpeg_bytes: bytes, split: str)`
   - `get_training_images(db, class_id: int) -> list[TrainingImage]`

5. **Create `detection/detector.py`:**
   ```python
   from ultralytics import YOLO
   import numpy as np

   class DetectorService:
       def __init__(self, model_path: str, confidence: float):
           self.model = YOLO(model_path)  # downloads yolov8n.pt on first run
           self.confidence = confidence

       def predict(self, frame: np.ndarray) -> list[dict]:
           results = self.model.predict(frame, conf=self.confidence, verbose=False)
           detections = []
           for r in results[0].boxes:
               detections.append({
                   "class_id": int(r.cls),
                   "class_name": self.model.names[int(r.cls)],
                   "confidence": float(r.conf),
                   "bbox": r.xyxyn[0].tolist()  # normalised [x1,y1,x2,y2]
               })
           return detections

       def reload(self, new_model_path: str):
           self.model = YOLO(new_model_path)
   ```

6. **Create `detection/annotator.py`:**
   ```python
   import cv2, numpy as np

   class AnnotationRenderer:
       COLOURS = [(0,255,0), (255,0,0), (0,0,255), (255,165,0)]  # cycle by class_id

       def draw(self, frame: np.ndarray, detections: list[dict]) -> np.ndarray:
           h, w = frame.shape[:2]
           for det in detections:
               x1,y1,x2,y2 = [int(v*d) for v,d in zip(det["bbox"], [w,h,w,h])]
               colour = self.COLOURS[det["class_id"] % len(self.COLOURS)]
               cv2.rectangle(frame, (x1,y1), (x2,y2), colour, 2)
               label = f"{det['class_name']} {det['confidence']:.2f}"
               cv2.putText(frame, label, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
           return frame
   ```

7. **Create `detection/logger.py`:**
   ```python
   import time
   from database.crud import log_detections
   from database.connection import SessionLocal

   class DetectionLoggerService:
       def __init__(self, session_id: int, interval: int):
           self.session_id = session_id
           self.interval = interval
           self._buffer = []
           self._last_flush = time.time()

       def push(self, detections: list[dict]):
           self._buffer.extend(detections)
           if time.time() - self._last_flush >= self.interval:
               self._flush()

       def _flush(self):
           if not self._buffer: return
           with SessionLocal() as db:
               log_detections(db, self.session_id, self._buffer)
           self._buffer.clear()
           self._last_flush = time.time()
   ```

---

### Phase 3: Camera Thread & Training Service

1. **Create `camera/camera_thread.py`:**
   ```python
   import cv2
   from PyQt6.QtCore import QThread, pyqtSignal
   import numpy as np

   class CameraThread(QThread):
       frame_ready = pyqtSignal(np.ndarray)
       error = pyqtSignal(str)

       def __init__(self, camera_index: int):
           super().__init__()
           self.camera_index = camera_index
           self._running = False
           self._capture_next = False

       def run(self):
           cap = cv2.VideoCapture(self.camera_index)
           if not cap.isOpened():
               self.error.emit(f"Cannot open camera index {self.camera_index}")
               return
           self._running = True
           while self._running:
               ret, frame = cap.read()
               if not ret: continue
               frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
               self.frame_ready.emit(frame)
           cap.release()

       def stop(self):
           self._running = False
           self.wait()
   ```

2. **Create `training/dataset_builder.py`:**
   - `build_dataset(class_id: int, class_name: str, all_class_names: list[str]) -> str`
   - Loads all `TrainingImage` rows for `class_id` from DB via `crud.get_training_images()`.
   - Writes JPEG bytes to `/tmp/yolo_dataset/images/train/` and `/tmp/yolo_dataset/images/val/` (80/20 split).
   - Creates dummy YOLO annotation `.txt` files (whole-image bounding box `0 0.5 0.5 1.0 1.0`) — sufficient for initial custom training.
   - Writes `/tmp/yolo_dataset/dataset.yaml`:
     ```yaml
     path: /tmp/yolo_dataset
     train: images/train
     val: images/val
     nc: <total_class_count>
     names: [<all class names in order>]
     ```
   - Returns path to `dataset.yaml`.

3. **Create `training/trainer.py`:**
   ```python
   from PyQt6.QtCore import QThread, pyqtSignal
   from ultralytics import YOLO

   class TrainingThread(QThread):
       progress = pyqtSignal(str)
       finished = pyqtSignal(str)   # emits path to best.pt
       failed = pyqtSignal(str)

       def __init__(self, base_model_path: str, dataset_yaml: str):
           super().__init__()
           self.base_model_path = base_model_path
           self.dataset_yaml = dataset_yaml

       def run(self):
           try:
               model = YOLO(self.base_model_path)
               results = model.train(
                   data=self.dataset_yaml,
                   epochs=50,
                   imgsz=640,
                   project="models",
                   name="custom",
                   exist_ok=True,
                   verbose=False
               )
               best = str(results.save_dir / "weights/best.pt")
               self.finished.emit(best)
           except Exception as e:
               self.failed.emit(str(e))
   ```

---

### Phase 4: PyQt6 GUI

1. **Create `gui/camera_widget.py`:**
   - Class `CameraWidget(QWidget)`.
   - Layout: `QHBoxLayout` with a `QLabel` (camera feed, fixed 800×600) on the left and a `QVBoxLayout` sidebar on the right.
   - Sidebar contains: `QLabel` for FPS counter, `QListWidget` showing current-frame detections, `QPushButton("Pause/Resume")`.
   - Slot `update_frame(frame: np.ndarray, detections: list[dict])`:
     - Calls `AnnotationRenderer.draw(frame, detections)`.
     - Converts numpy RGB array → `QImage(data, w, h, QImage.Format.Format_RGB888)` → `QPixmap.fromImage()` → sets on `QLabel`.
     - Updates `QListWidget` with detection class names + confidence.

2. **Create `gui/history_widget.py`:**
   - Class `HistoryWidget(QWidget)`.
   - Layout: `QVBoxLayout` with `QPushButton("Refresh")` and `QTableWidget` (columns: ID, Timestamp, Class, Confidence, Session).
   - On `Refresh` click: call `crud.get_recent_detections(db, limit=100)`, populate table rows.
   - Add `QLineEdit` search bar that filters table rows by class name in real time using `QTableWidget.setRowHidden()`.

3. **Create `gui/add_object_widget.py`:**
   - Class `AddObjectWidget(QWidget)`.
   - Layout: `QVBoxLayout` containing:
     - `QLineEdit` for new class name.
     - `QTextEdit` for optional description.
     - `QLabel` showing live camera preview (reuses last frame from `CameraThread`).
     - `QPushButton("Capture Frame")` — calls `crud.save_training_image()` with current frame as JPEG bytes (`cv2.imencode('.jpg', frame)[1].tobytes()`).
     - `QProgressBar` showing captured count (target: 30).
     - `QPushButton("Train Model")` — disabled until count ≥ 20; on click starts `TrainingThread`.
     - `QLabel` for training status messages (connected to `TrainingThread.progress` signal).
   - On `TrainingThread.finished`: call `crud.create_custom_class()`, update `.env` `MODEL_PATH`, call `DetectorService.reload(best_pt_path)`, emit signal to `MainWindow` to show success dialog.

4. **Create `gui/main_window.py`:**
   - Class `MainWindow(QMainWindow)`.
   - `__init__`:
     1. Instantiate `Settings`, `DatabaseService`, `DetectorService`, `DetectionLoggerService`.
     2. Call `crud.create_session(model_path)` → store `session_id`.
     3. Instantiate `CameraThread(settings.camera_index)`.
     4. Create `QTabWidget` with three tabs: `CameraWidget`, `HistoryWidget`, `AddObjectWidget`.
     5. Connect `CameraThread.frame_ready` signal → `self._on_frame(frame)`.
     6. Start `CameraThread`.
   - `_on_frame(frame)`:
     1. Run `DetectorService.predict(frame)` → `detections`.
     2. Push to `DetectionLoggerService`.
     3. Call `CameraWidget.update_frame(frame, detections)`.
     4. Pass frame reference to `AddObjectWidget` for its preview label.
   - `closeEvent`: call `CameraThread.stop()`, `crud.close_session()`, close DB connections.

5. **Create `main.py`:**
   ```python
   import sys
   from PyQt6.QtWidgets import QApplication
   from gui.main_window import MainWindow

   if __name__ == "__main__":
       app = QApplication(sys.argv)
       app.setApplicationName("Object Detection System")
       window = MainWindow()
       window.setWindowTitle("Object Detection & Recognition")
       window.resize(1200, 800)
       window.show()
       sys.exit(app.exec())
   ```

---

### Phase 5: Integration & Testing

1. Run the full application to verify end-to-end flow:
   ```bash
   python main.py
   ```
   - Verify camera feed renders with bounding boxes.
   - Verify detection rows appear in PostgreSQL: `psql -U objdet_user objdet_db -c "SELECT COUNT(*) FROM detections;"`

2. Install dev dependencies: `pip install pytest pytest-qt black ruff`

3. Write `tests/test_detector.py`:
   ```python
   import numpy as np
   from detection.detector import DetectorService
   from config import settings

   def test_predict_returns_list():
       svc = DetectorService(settings.model_path, 0.5)
       dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
       result = svc.predict(dummy_frame)
       assert isinstance(result, list)
   ```

4. Write `tests/test_crud.py`: test `create_session`, `log_detections`, `get_recent_detections` against a test PostgreSQL database (set `TEST_DATABASE_URL` in `.env.test`).

5. Run tests: `pytest tests/ -v`

6. Lint and format: `black . && ruff check .`

---

## 7. Extension Points (Adding New Objects Without Retraining)

The COCO pre-trained model covers 80 classes. The `object_classes` table stores all 80 on seed. To check if an object is already detectable:

```bash
# Query classes with source='coco'
psql -U objdet_user objdet_db -c "SELECT name FROM object_classes WHERE source='coco' ORDER BY name;"
```

If the object is not in COCO, use the "Add Object" tab (Phase 3-4) to capture images and fine-tune. The `TrainingThread` transfers weights from the existing model (`--pretrained`), so it only needs ~20-50 images per new class and ~5-10 minutes of training on CPU (faster with GPU).

---

## 8. Environment Variables Reference

| Variable | Example Value | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg2://objdet_user:objdet_pass@localhost:5432/objdet_db` | SQLAlchemy connection string |
| `MODEL_PATH` | `models/yolov8n.pt` | Path to active YOLO weights file |
| `CAMERA_INDEX` | `0` | OpenCV camera index (0 = default webcam) |
| `DETECTION_CONFIDENCE` | `0.5` | Minimum confidence threshold (0.0–1.0) |
| `LOG_INTERVAL_SECONDS` | `1` | How often to flush detection buffer to DB |
