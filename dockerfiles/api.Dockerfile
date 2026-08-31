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

# Install Python dependencies (cached layer — only rebuilds when
# requirements.txt changes)
COPY yeast_lifespan_machine/apis/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/requirements.txt && \
    rm /tmp/requirements.txt

# ── Application code ────────────────────────────────────────────
COPY yeast_lifespan_machine ./yeast_lifespan_machine
# Static HTML pages (mounted by FastAPI at /api/static; see apis/app.py)
COPY frontend ./frontend

# ── Ports ────────────────────────────────────────────────────────
# Main API
EXPOSE 8006

# ── Runtime configuration ────────────────────────────────────────
# Override at runtime:
#   docker run -e YLM_ENVIRONMENT=prod ...
ENV YLM_ENVIRONMENT=dev

# Default: run the main API. This image is shared by several services in
# docker-compose.publication.yml (main API, processor API, and the Streamlit
# dashboard), each of which overrides `command` as needed. ENTRYPOINT is
# `bash -c`, so an overriding command must be a single string / one-element list.
ENTRYPOINT ["bash", "-c"]
CMD ["python -m yeast_lifespan_machine.apis.main --app main"]
