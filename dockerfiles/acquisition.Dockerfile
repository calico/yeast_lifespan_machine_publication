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

# The acquisition webapp needs the API server stack (apis/requirements.txt:
# fastapi, uvicorn, aiomysql, ...) plus the acquisition hardware layer
# (requirements/acquisition.txt: base scientific stack + pyserial, NO napari —
# the browser is the display). Cached layer — only rebuilds when the requirement
# files change.
COPY yeast_lifespan_machine/apis/requirements.txt /tmp/requirements.api.txt
COPY requirements/ /tmp/requirements/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/requirements.api.txt -r /tmp/requirements/acquisition.txt && \
    rm -rf /tmp/requirements.api.txt /tmp/requirements

# ── Application code ────────────────────────────────────────────
COPY yeast_lifespan_machine ./yeast_lifespan_machine
# Static HTML pages (mounted by FastAPI at /api/static; see apis/acquisition/app.py)
COPY frontend ./frontend

# Bake the mocked camera's device-geometry cache into the image (~1 min, one
# time). Without this the ~1 min flatten runs on first snap of every fresh
# container. See mocked_hardware/mocked_interfaces/mocked_dxf_scene.py.
RUN python -c "from yeast_lifespan_machine.hardware_control.mocked_hardware.mocked_interfaces.mocked_dxf_scene import get_scene; assert get_scene().enabled, 'DXF geometry bake failed'"

# ── Ports ────────────────────────────────────────────────────────
# Acquisition API
EXPOSE 8013

ENV YLM_ENVIRONMENT=dev

# Single worker; the app owns per-process hardware singletons + a camera
# subprocess (mp spawn). ENTRYPOINT is `bash -c` so an overriding command in
# compose can be a single string, matching the other images.
ENTRYPOINT ["bash", "-c"]
CMD ["python -m yeast_lifespan_machine.apis.main --app acquisition"]
