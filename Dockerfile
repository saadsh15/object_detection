# ============================================================
# Stage 1: Builder
# Installs all Python dependencies so only compiled wheels
# end up in the final image — no gcc/g++ in production.
# ============================================================
FROM python:3.14-slim AS builder

WORKDIR /build

# System build tools needed to compile psycopg2 and Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    libffi-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to maximise layer cache reuse
COPY requirements.txt .

# Install into a user-local prefix so we can COPY the whole tree cleanly
RUN pip install --no-cache-dir --user -r requirements.txt


# ============================================================
# Stage 2: Runtime
# Lean image with only the libraries the app needs to run.
# ============================================================
FROM python:3.14-slim AS runtime

# ---------- System runtime libraries ----------
# PyQt6 / Qt6 needs X11, XCB, fonts, and D-Bus.
# OpenCV needs libGL and glib.
# psycopg2 needs libpq at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    # PostgreSQL client runtime
    libpq5 \
    # OpenGL / OpenCV
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    # Qt6 / PyQt6 display stack
    libx11-6 \
    libx11-xcb1 \
    libxcb1 \
    libxcb-cursor0 \
    libxcb-icccm4 \
    libxcb-image0 \
    libxcb-keysyms1 \
    libxcb-randr0 \
    libxcb-render-util0 \
    libxcb-shape0 \
    libxcb-xinerama0 \
    libxcb-xkb1 \
    libxkbcommon0 \
    libxkbcommon-x11-0 \
    libdbus-1-3 \
    libfontconfig1 \
    libfreetype6 \
    # Media / webcam support
    v4l-utils \
    && rm -rf /var/lib/apt/lists/*

# ---------- Non-root user ----------
RUN useradd -m -u 1000 -s /bin/bash appuser

WORKDIR /app

# Copy installed Python packages from builder stage
COPY --from=builder /root/.local /home/appuser/.local

# Copy application source (chown so appuser can write logs / models)
COPY --chown=appuser:appuser . .

# Make entrypoint executable
RUN chmod +x /app/entrypoint.sh

USER appuser

# ---------- Environment ----------
ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    # Tell Qt to use the XCB (X11) platform plugin
    QT_QPA_PLATFORM=xcb \
    # Suppress Qt warnings about accessibility
    QT_ACCESSIBILITY=0

ENTRYPOINT ["/app/entrypoint.sh"]
