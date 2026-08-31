"""OME-Zarr subsystem for yeast lifespan machine experiments.

Modules (import submodules directly; this package intentionally does no eager
re-exporting to avoid pulling Django/dask at import time):

- ``conversion``      — TIFF → OME-Zarr HCS plate conversion (``create_hcs_plate``,
                        ``convert_tiffs_to_zarr``, store helpers).
- ``watcher``         — live-acquisition incremental writer.
- ``watcher_manager`` — launches/monitors one ``watcher`` per experiment.
- ``rois``            — build an ROI-only HCS plate from ProcessedCatchers.
- ``describe_rois``   — summarize a plate's structure (text / JSON).
- ``access``          — store opener + the uniform 7-D image reader
                        (``open_zarr_group``, ``open_image_reader``).

See ``README.md`` in this directory for formats, level conventions, and CLI usage.
"""
