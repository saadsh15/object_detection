# Docker Setup — Object Detection System

## Prerequisites

- Docker Engine 24+
- Docker Compose v2 (`docker compose` not `docker-compose`)
- A connected webcam at `/dev/video0`
- A running X server (you're on a Linux desktop, so this is already true)

---

## First-time setup

### 1. Allow the container to access your X display

Run this once per login session on the host:

```bash
xhost +local:docker
```

To make it permanent, add it to `~/.profile` or `~/.xinitrc`.

### 2. Build and start

```bash
docker compose up --build
```

The first build will take several minutes — PyTorch alone is ~2 GB.
On subsequent runs, Docker's layer cache makes it fast.

The entrypoint automatically:
1. Runs `alembic upgrade head` (applies any new migrations)
2. Runs `scripts/seed_coco_classes.py` (idempotent — safe to re-run)
3. Launches the Qt desktop window

---

## Common commands

| Action | Command |
|---|---|
| Start (background) | `docker compose up -d` |
| Start (with logs) | `docker compose up` |
| Stop | `docker compose down` |
| Stop + wipe DB data | `docker compose down -v` |
| Rebuild app image | `docker compose build app` |
| View app logs | `docker compose logs -f app` |
| Open psql shell | `docker compose exec db psql -U objdet_user objdet_db` |

---

## Webcam troubleshooting

If the app opens but shows "Cannot open camera at index 0":

1. Check your camera device path on the host:
   ```bash
   ls /dev/video*
   ```
2. If it's not `/dev/video0`, edit `docker-compose.yml` under `app.devices`:
   ```yaml
   devices:
     - /dev/video1:/dev/video0   # map host video1 → container video0
   ```

---

## GPU acceleration (optional)

If you have an NVIDIA GPU and want faster inference:

1. Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
2. Add to the `app` service in `docker-compose.yml`:
   ```yaml
   deploy:
     resources:
       reservations:
         devices:
           - driver: nvidia
             count: 1
             capabilities: [gpu]
   ```

---

## Persistent data

| Data | Volume | Notes |
|---|---|---|
| PostgreSQL database | `pg_data` | Detections, sessions, training images |
| Custom model weights | `models_data` | Weights trained via the "Add Object" tab |

Both volumes survive `docker compose down`. Use `docker compose down -v` to wipe them.

---

## Environment variables

All variables are set in `docker-compose.yml` under `app.environment`.
The `DATABASE_URL` is automatically set to point to the `db` service — do not change it to `localhost`.
