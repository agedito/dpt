FROM nvidia/cuda:12.6.0-cudnn-runtime-ubuntu22.04

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    ORT_LOGGING_LEVEL=3

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3-pip \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf python3.10 /usr/bin/python \
    && ln -sf python3.10 /usr/bin/python3

WORKDIR /app

# ── Capa 1: onnxruntime-gpu + transformers (pesado, raramente cambia) ──
RUN pip install --no-cache-dir \
    "onnxruntime-gpu==1.19.2" \
    "transformers==4.46.3"

# ── Capa 2: dependencias de visión ────────────────────────────────────
RUN pip install --no-cache-dir \
    "numpy==1.26.4" \
    "opencv-python-headless==4.11.0.86" \
    "Pillow==11.0.0"

# ── Capa 3: servidor ──────────────────────────────────────────────────
RUN pip install --no-cache-dir \
    "fastapi==0.115.5" \
    "uvicorn[standard]==0.32.1" \
    "pydantic==2.10.2" \
    "pydantic-settings==2.6.1" \
    "python-multipart==0.0.12"

# ── Capa 4: código (cambia con frecuencia) ────────────────────────────
COPY lib/ /app/lib/
RUN python -c "from lib import DPTDepthEstimator; print('lib OK')"

VOLUME ["/models", "/data", "/output"]

COPY server/ /app/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
