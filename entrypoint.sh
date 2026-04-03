#!/bin/bash
set -e

echo "[entrypoint] Running database migrations..."
alembic upgrade head

echo "[entrypoint] Seeding COCO classes (safe to re-run)..."
python scripts/seed_coco_classes.py

echo "[entrypoint] Starting Object Detection app..."
exec python main.py
