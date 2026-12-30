FROM python:3.12-slim

ARG ONNX_RUNTIME_MODE=cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    INK2SIM_MODELS_DIR=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    ngspice \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
COPY configs/ ./configs/

RUN uv pip install --system --no-cache . && \
    if [ "$ONNX_RUNTIME_MODE" = "gpu" ]; then \
      uv pip install --system --no-cache "onnxruntime-gpu[cuda,cudnn]>=1.19" "onnx>=1.16"; \
    else \
      uv pip install --system --no-cache "onnxruntime>=1.19" "onnx>=1.16"; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -sf http://127.0.0.1:8000/api/v1/health || exit 1

CMD ["uvicorn", "ink2sim.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
