import pytest

from database.connection import SessionLocal
from database.crud import (
    close_session,
    create_custom_class,
    create_session,
    get_all_classes,
    get_recent_detections,
    get_training_images,
    log_detections,
    save_training_image,
)


@pytest.fixture()
def db():
    """Provide a DB session that rolls back after each test."""
    session = SessionLocal()
    yield session
    session.rollback()
    session.close()


def test_create_and_close_session(db):
    s = create_session(db, "models/yolov8n.pt")
    assert s.id is not None
    assert s.ended_at is None
    close_session(db, s.id)
    db.expire_all()
    refreshed = db.get(type(s), s.id)
    assert refreshed.ended_at is not None


def test_log_and_retrieve_detections(db):
    s = create_session(db, "models/yolov8n.pt")
    detections = [
        {"class_name": "person", "confidence": 0.95, "bbox": [0.1, 0.1, 0.5, 0.9]},
        {"class_name": "cat", "confidence": 0.82, "bbox": [0.5, 0.2, 0.9, 0.8]},
    ]
    log_detections(db, s.id, detections)
    recent = get_recent_detections(db, limit=10)
    class_names = [r.object_class.name for r in recent]
    assert "person" in class_names
    assert "cat" in class_names


def test_get_all_classes_returns_80(db):
    classes = get_all_classes(db)
    coco_classes = [c for c in classes if c.source == "coco"]
    assert len(coco_classes) == 80


def test_create_custom_class(db):
    obj = create_custom_class(db, "_test_rubber_duck_", "test object")
    assert obj.id is not None
    assert obj.source == "custom"


def test_save_and_retrieve_training_image(db):
    obj = create_custom_class(db, "_test_training_img_", None)
    fake_jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 100  # minimal JPEG header stub
    save_training_image(db, obj.id, fake_jpeg, split="train")
    images = get_training_images(db, obj.id)
    assert len(images) == 1
    assert images[0].split == "train"
