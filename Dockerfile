FROM python:3.12-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_OFFLINE=true \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp

WORKDIR /app

RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' \
    /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --cache-dir /root/.cache/pip --timeout 120 --no-deps \
      torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-ui.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --cache-dir /root/.cache/pip --timeout 120 -r requirements-ui.txt \
    && python -m pip check

COPY monprojet/ monprojet/
COPY ui/ ui/
COPY configs/ configs/
COPY .streamlit/config.toml .streamlit/config.toml

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --no-create-home appuser \
    && mkdir -p /app/results /app/yolo /app/data/clips \
    && chown -R appuser:appuser /app/results

USER 10001:10001
EXPOSE 8501 9100
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"
CMD ["python", "-m", "ui.serve"]
