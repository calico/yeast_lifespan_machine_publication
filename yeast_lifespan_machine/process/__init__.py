"""Catcher-patch processing pipeline for the Yeast Lifespan Machine.

Runs entirely locally: local MySQL via the Django ORM, local raw images, no
cloud storage. See ``run_process_experiment.py`` for the entry point (it is
launched by the pipeline API, ``apis/pipeline_api.py``).
"""

__version__ = "0.0.0"
