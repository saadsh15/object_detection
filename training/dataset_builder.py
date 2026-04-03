import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from database.connection import SessionLocal
from database.crud import get_training_images

DATASET_ROOT = Path("/tmp/yolo_dataset")


def build_dataset(
    class_id: int,
    class_name: str,
    all_class_names: list[str],
) -> str:
    """Load training images for class_id from DB and write a YOLO dataset to disk.

    Returns the path to the generated dataset.yaml file.
    All images for the target class are split 80/20 train/val.
    A whole-image bounding box annotation is used as the label for each image.
    """
    # Clear and recreate dataset directory
    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)

    train_img = DATASET_ROOT / "images" / "train"
    val_img = DATASET_ROOT / "images" / "val"
    train_lbl = DATASET_ROOT / "labels" / "train"
    val_lbl = DATASET_ROOT / "labels" / "val"
    for d in (train_img, val_img, train_lbl, val_lbl):
        d.mkdir(parents=True, exist_ok=True)

    # Load all captured frames from the database
    with SessionLocal() as db:
        images = get_training_images(db, class_id)

    if not images:
        raise ValueError(f"No training images found for class_id={class_id}")

    random.shuffle(images)
    split_idx = max(1, int(len(images) * 0.8))
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    # Determine the YOLO class index for this custom class
    yolo_class_idx = all_class_names.index(class_name) if class_name in all_class_names else len(all_class_names) - 1

    def _write_pair(img_record, img_dir: Path, lbl_dir: Path, idx: int) -> None:
        # Decode JPEG bytes → numpy array
        arr = np.frombuffer(img_record.image_data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        img_path = img_dir / f"{idx:05d}.jpg"
        cv2.imwrite(str(img_path), frame)

        # Whole-image bounding box annotation: class cx cy w h (all normalised)
        lbl_path = lbl_dir / f"{idx:05d}.txt"
        lbl_path.write_text(f"{yolo_class_idx} 0.5 0.5 1.0 1.0\n")

    for i, rec in enumerate(train_imgs):
        _write_pair(rec, train_img, train_lbl, i)
    for i, rec in enumerate(val_imgs):
        _write_pair(rec, val_img, val_lbl, i)

    # Write dataset.yaml
    dataset_yaml = DATASET_ROOT / "dataset.yaml"
    yaml_content = {
        "path": str(DATASET_ROOT),
        "train": "images/train",
        "val": "images/val",
        "nc": len(all_class_names),
        "names": all_class_names,
    }
    dataset_yaml.write_text(yaml.dump(yaml_content, default_flow_style=False))

    return str(dataset_yaml)
