from datetime import datetime

from sqlalchemy import (
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    LargeBinary,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class ObjectClass(Base):
    __tablename__ = "object_classes"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    # 'coco' for pre-trained COCO classes, 'custom' for user-added classes
    source: Mapped[str] = mapped_column(String(20), nullable=False, default="coco")
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )

    detections: Mapped[list["Detection"]] = relationship(
        "Detection", back_populates="object_class", cascade="all, delete-orphan"
    )
    training_images: Mapped[list["TrainingImage"]] = relationship(
        "TrainingImage", back_populates="object_class", cascade="all, delete-orphan"
    )


class DetectionSession(Base):
    __tablename__ = "detection_sessions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # Stores the path to the YOLO weights file used during this session
    model_path: Mapped[str] = mapped_column(String(255), nullable=False)

    detections: Mapped[list["Detection"]] = relationship(
        "Detection", back_populates="session", cascade="all, delete-orphan"
    )


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("detection_sessions.id", ondelete="CASCADE"), nullable=False
    )
    class_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("object_classes.id"), nullable=False
    )
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    # Bounding box corners normalised to 0–1 relative to frame dimensions
    bbox_x1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x2: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y2: Mapped[float] = mapped_column(Float, nullable=False)
    # Optional JPEG thumbnail cropped around the detected object
    frame_snapshot: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )

    session: Mapped["DetectionSession"] = relationship(
        "DetectionSession", back_populates="detections"
    )
    object_class: Mapped["ObjectClass"] = relationship(
        "ObjectClass", back_populates="detections"
    )


class TrainingImage(Base):
    __tablename__ = "training_images"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    class_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("object_classes.id", ondelete="CASCADE"), nullable=False
    )
    # Raw JPEG bytes of the captured frame
    image_data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    # 'train' or 'val' — assigned at capture time
    split: Mapped[str] = mapped_column(String(10), nullable=False, default="train")
    captured_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )

    object_class: Mapped["ObjectClass"] = relationship(
        "ObjectClass", back_populates="training_images"
    )
