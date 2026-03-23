# ── Stage 1: heavy deps (torch, timm, realesrgan) ─────────────────────────────
FROM python:3.10-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Numpy first — pin before torch pulls in 2.x
RUN pip install "numpy==1.26.4"

# Torch CPU (big layer — cached unless version changes)
RUN pip install \
        "torch==2.2.2" \
        "torchvision==0.17.2" \
        --index-url https://download.pytorch.org/whl/cpu

# ESRGAN stack (another heavy layer)
RUN pip install \
        "basicsr==1.4.2" \
        "facexlib==0.3.0" \
        "gfpgan==1.3.8" \
        "realesrgan==0.3.0"

# ── Stage 2: application deps ─────────────────────────────────────────────────
FROM base AS app

RUN pip install \
        "timm==0.9.16" \
        "transformers==4.46.3" \
        "huggingface_hub==0.27.1" \
        "onnx==1.17.0" \
        "onnxsim==0.4.36" \
        "onnxruntime==1.21.0" \
        "fastapi==0.115.12" \
        "uvicorn[standard]==0.34.0" \
        "jinja2==3.1.6" \
        "python-multipart==0.0.20" \
        "opencv-python-headless==4.11.0.86" \
        "requests==2.32.3"

# Re-pin numpy after all packages — some deps (basicsr/realesrgan) upgrade it to 2.x
RUN pip install "numpy==1.26.4"

# Clone MiDaS repo (needed by MiDaSConverter)
RUN git clone --depth 1 https://github.com/intel-isl/MiDaS.git /opt/MiDaS

WORKDIR /app
COPY converters/ /app/converters/
COPY server/     /app/server/

# Models directory (mounted at runtime)
VOLUME ["/models"]

EXPOSE 8099

CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8099"]
