# Image for the Pipeline API (yeast_lifespan_machine.apis.pipeline_api).
#
# Unlike the slim `ylm-api` image, this one also carries the heavy pipeline
# dependencies (scipy/psutil for the catcher-patch pipeline; torch/torchvision/
# albumentations/peakutils/tables for the CV pipeline) because the API launches
# both pipelines as in-container subprocesses.

FROM python:3.11-slim

# ── System dependencies ─────────────────────────────────────────
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# ── Python environment ──────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DJANGO_ALLOW_ASYNC_UNSAFE=TRUE

WORKDIR /usr/src
ENV PYTHONPATH=/usr/src

# Install Python dependencies (cached layer — only rebuilds when a requirements
# file changes). Base API deps + pipeline extras + CPU-only torch/torchvision.
COPY yeast_lifespan_machine/apis/requirements.txt /tmp/api-requirements.txt
COPY dockerfiles/processor.requirements.txt /tmp/processor-requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/api-requirements.txt && \
    pip install --no-cache-dir -r /tmp/processor-requirements.txt && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.5.1 torchvision==0.20.1 && \
    rm /tmp/api-requirements.txt /tmp/processor-requirements.txt

# ── Application code ────────────────────────────────────────────
COPY yeast_lifespan_machine ./yeast_lifespan_machine
COPY frontend ./frontend

# ── Ports ────────────────────────────────────────────────────────
# Pipeline API
EXPOSE 8012

ENV YLM_ENVIRONMENT=dev

# ENTRYPOINT is `bash -c`, so an overriding `command` must be a single string /
# one-element list (matches api.Dockerfile's convention).
ENTRYPOINT ["bash", "-c"]
CMD ["python -m yeast_lifespan_machine.apis.main --app pipeline"]
