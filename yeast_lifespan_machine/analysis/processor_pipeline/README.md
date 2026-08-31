# Processing pipeline helpers

Shared, low-level building blocks used across the codebase:

- `data_access.py` / `cloud_data_access.py` — image access (`ImageLoader`,
  `ImagePaths`) for local and cloud-backed raw images.
- `utilities.py` — catcher finding, template matching, focus, 8-bit conversion.
- `processor.py` — catcher/ROI processing built on `data_access` + `utilities`.
- `update_t_offsets.py` — update acquisition timestamps from image metadata.
- `timelapse_img_statistics.py` — dask job computing per-catcher, per-timepoint
  image statistics (intensity, size, foci metrics) from the processed stacks and
  CV segmentation masks, written to a parquet file.

## Running an experiment through the pipeline

To process an experiment, use the catcher-patch pipeline in
`yeast_lifespan_machine.process` (via the Pipeline API `POST /process`, or by
invoking `python -m yeast_lifespan_machine.process.run_process_experiment`
directly), followed by the CV pipeline in `yeast_lifespan_machine.processor_cv`
(`POST /cv`).
