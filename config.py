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
