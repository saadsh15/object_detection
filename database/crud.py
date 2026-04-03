from datetime import datetime

from sqlalchemy.orm import Session, joinedload

from database.models import Detection, DetectionSession, ObjectClass, TrainingImage


def create_session(db: Session, model_path: str) -> DetectionSession:
    session = DetectionSession(model_path=model_path)
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def close_session(db: Session, session_id: int) -> None:
    session = db.get(DetectionSession, session_id)
    if session:
        session.ended_at = datetime.now()
        db.commit()


def log_detections(db: Session, session_id: int, detections: list[dict]) -> None:
    """Bulk-insert a batch of detection dicts into the detections table.

    Each dict must contain: class_name (str), confidence (float),
    bbox ([x1, y1, x2, y2] normalised floats).
    Unknown class names are silently skipped.
    """
    # Build a name→id lookup to avoid per-row queries
    names = {d["class_name"] for d in detections}
    rows = db.query(ObjectClass).filter(ObjectClass.name.in_(names)).all()
    name_to_id = {row.name: row.id for row in rows}

    objects = []
    for det in detections:
        class_id = name_to_id.get(det["class_name"])
        if class_id is None:
            continue
        bbox = det["bbox"]
        objects.append(
            Detection(
                session_id=session_id,
                class_id=class_id,
                confidence=det["confidence"],
                bbox_x1=bbox[0],
                bbox_y1=bbox[1],
                bbox_x2=bbox[2],
                bbox_y2=bbox[3],
            )
        )

    if objects:
        db.add_all(objects)
        db.commit()


def get_recent_detections(db: Session, limit: int = 100) -> list[Detection]:
    return (
        db.query(Detection)
        .options(joinedload(Detection.object_class))
        .order_by(Detection.detected_at.desc())
        .limit(limit)
        .all()
    )


def get_all_classes(db: Session) -> list[ObjectClass]:
    return db.query(ObjectClass).order_by(ObjectClass.name).all()


def create_custom_class(
    db: Session, name: str, description: str | None = None
) -> ObjectClass:
    obj = ObjectClass(name=name, source="custom", description=description)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj


def save_training_image(
    db: Session, class_id: int, jpeg_bytes: bytes, split: str = "train"
) -> TrainingImage:
    img = TrainingImage(class_id=class_id, image_data=jpeg_bytes, split=split)
    db.add(img)
    db.commit()
    db.refresh(img)
    return img


def get_training_images(db: Session, class_id: int) -> list[TrainingImage]:
    return (
        db.query(TrainingImage)
        .filter(TrainingImage.class_id == class_id)
        .all()
    )
