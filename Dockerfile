FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt pyproject.toml README.md /app/

RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install -r requirements.txt && \
    python3 -m pip install peft && \
    python3 -m pip install --index-url https://download.pytorch.org/whl/cu121 \
        --force-reinstall \
        torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1

COPY configs /app/configs
COPY src /app/src
COPY yolo11n.pt /app/yolo11n.pt
COPY docker/vertex_entrypoint.sh /app/docker/vertex_entrypoint.sh

RUN chmod +x /app/docker/vertex_entrypoint.sh

ENV PYTHONPATH=/app/src

ENTRYPOINT ["/app/docker/vertex_entrypoint.sh"]
