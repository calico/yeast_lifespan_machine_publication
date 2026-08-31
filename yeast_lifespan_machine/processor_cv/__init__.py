"""CV inference pipeline for the Yeast Lifespan Machine.

Runs entirely locally: local MySQL via the Django ORM, local catcher JPGs, and
local model weights (under ``data/cv_weights``) — no cloud storage. See
``script/run_cv_pipeline.py`` for the entry point (it is launched by the
pipeline API, ``apis/pipeline_api.py``).
"""

__version__ = "0.0.0"
