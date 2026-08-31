"""Shared image-access and processing helpers.

Provides the low-level image access layer (``data_access``, ``cloud_data_access``),
catcher/registration utilities (``utilities``, ``processor``), acquisition-time
offset updates (``update_t_offsets``), and the per-catcher time-lapse image
statistics job (``timelapse_img_statistics``).

The legacy SLURM script-generation pipeline (``processor_pipeline_tool`` and its
templates) has been removed; use ``yeast_lifespan_machine.process`` and the
pipeline API instead.
"""
