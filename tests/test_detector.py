import numpy as np
import pytest

from config import settings
from detection.detector import DetectorService


@pytest.fixture(scope="module")
def detector():
    return DetectorService(settings.model_path, confidence=0.5)


def test_predict_blank_frame_returns_list(detector):
    """Inference on a blank frame must return a list (empty is fine)."""
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    result = detector.predict(frame)
    assert isinstance(result, list)


def test_predict_result_structure(detector):
    """Each detection dict must contain the required keys with correct types."""
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    result = detector.predict(frame)
    for det in result:
        assert "class_id" in det and isinstance(det["class_id"], int)
        assert "class_name" in det and isinstance(det["class_name"], str)
        assert "confidence" in det and 0.0 <= det["confidence"] <= 1.0
        assert "bbox" in det and len(det["bbox"]) == 4


def test_reload_does_not_raise(detector):
    """Hot-reloading with the same model path must not raise."""
    detector.reload(settings.model_path)
