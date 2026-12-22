# ── base: CUDA 12.1 + cuDNN 8 runtime, Ubuntu 22.04 ─────────────────────────
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# Non-interactive apt (tzdata otherwise blocks on a timezone prompt)
ENV DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC

# Python 3.12 isn't in Ubuntu 22.04's default repos — use the deadsnakes PPA
RUN apt-get update && apt-get install -y --no-install-recommends software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv curl \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12 \
    && ln -sf /usr/bin/python3.12 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.12 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (cached layer unless requirements change)
COPY requirements-docker.txt constraints-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt -c constraints-docker.txt

# Copy application code
COPY handwriting2md.py service.py ./

# Default mount-points (overridden by docker-compose volumes)
RUN mkdir -p /input /output

# ── runtime environment ───────────────────────────────────────────────────────
# MODEL_ID / POLL_INTERVAL / DPI / QUANTIZE can all be overridden in
# docker-compose.yml under `environment:`.
ENV PYTORCH_ALLOC_CONF=expandable_segments:True \
    HF_HOME=/cache/huggingface \
    INPUT_DIR=/input \
    OUTPUT_DIR=/output \
    MODEL_ID=Qwen/Qwen2.5-VL-3B-Instruct \
    POLL_INTERVAL=300 \
    DPI=150 \
    QUANTIZE=""

# Unhealthy when the service loop has stopped updating its heartbeat file.
HEALTHCHECK --interval=60s --timeout=10s --start-period=120s \
    CMD ["python", "service.py", "--healthcheck"]

CMD ["python", "service.py"]
