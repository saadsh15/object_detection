"""
Seed the object_classes table with all 80 COCO class names.
Run once after applying migrations: python scripts/seed_coco_classes.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.connection import SessionLocal
from database.models import ObjectClass

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def seed() -> None:
    db = SessionLocal()
    try:
        existing = {row.name for row in db.query(ObjectClass.name).all()}
        new_classes = [
            ObjectClass(name=name, source="coco")
            for name in COCO_CLASSES
            if name not in existing
        ]
        if new_classes:
            db.add_all(new_classes)
            db.commit()
            print(f"Seeded {len(new_classes)} COCO classes.")
        else:
            print("COCO classes already seeded — nothing to do.")
    finally:
        db.close()


if __name__ == "__main__":
    seed()
