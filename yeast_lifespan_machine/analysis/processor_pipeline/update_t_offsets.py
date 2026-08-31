import datetime
import os
from multiprocessing.pool import ThreadPool
import re

import numpy as np
import pandas as pd

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import config

config_defaults = config.CONFIG


def get_timestamp(args):
    p, t, path = args
    if os.path.exists(path):
        created_time = datetime.datetime.fromtimestamp(os.path.getctime(path))
    else:
        created_time = None
    return dict(
        zip(("p", "t", "path", "created_time"), (p, t, path, created_time))
    )


def delta_to_minutes(r):
    delta = r.time_delta
    if delta is not pd.NaT:
        return delta.days * 24 * 60 + round(delta.seconds / 60)
    else:
        return None


def get_real_time_offsets(experiment_name, method="DB_MESSAGES"):
    """
    Used to calculate actual timeoffset of each image from T0 in a lifespan experiment.
    args:
        method <str> | "DB_MESSAGES" | "FILE_TIMESTAMPS"
    Example usage:
    import yeast_lifespan_machine as ylm
    experiment_name = 'YYYYMMDD_ExperimentName'
    experiment_config = ylm.db.ExperimentConfig.objects.get(name=experiment_name)
    t_array, t_array_str = get_real_timeoffset(experiment_config.name)
    experiment_config.img_to_time_offset = t_array_str
    experiment_config.save()
    """
    if method == "FILE_TIMESTAMPS":
        t_array = get_time_offset_from_file_timestamps(experiment_name)
    elif method == "DB_MESSAGES":
        t_array = get_time_offset_from_status_updates(experiment_name)
    else:
        raise UserWarning(
            f"Unknown method <{method}>. "
            "Please choose FILE_TIMESTAMPS or DB_MESSAGES."
        )
    return (t_array, ylm.db.models.array_to_string(t_array))


def get_time_offset_from_file_timestamps(experiment_name):
    raw_images = process.RawImages(
        experiment_name,
        config_defaults.get("RAW_IMAGES_DIR"),
        missing_images="ignore",
    )
    e = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    t_array = e.get_img_to_time_offset()
    num_p, num_z, num_c, num_t = t_array.shape
    paths = []
    for p in range(num_p):
        for t in range(num_t):
            paths.append(raw_images.get_img_absolute_path(p, t, 0, 0))
    with ThreadPool() as pool:
        results = pool.map(get_timestamp, paths)
    data = pd.DataFrame(results)
    t0 = data.loc[data.t == 0].created_time.values[0]
    data = data.assign(
        time_delta=data.created_time.apply(
            lambda t: (t - t0) if not pd.isnull(t) else None
        )
    )
    data = data.assign(offset_minutes=data.apply(delta_to_minutes, axis=1))
    pivoted = data[["p", "t", "offset_minutes"]].pivot(
        index="p", columns="t", values="offset_minutes"
    )
    for c in range(num_c):
        for z in range(num_z):
            t_array[:, z, c, :] = pivoted.to_numpy()
    return t_array


def get_time_offset_from_status_updates(experiment_name):
    e = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    img_t_offset_actual = np.zeros_like(e.get_img_to_time_offset())
    pattern = "Timepoint ([0-9]+) (STARTED|COMPLETED)"
    for m in e.experimentstatusupdate_set.all():
        if m.message.startswith("Timepoint"):
            match = re.match(pattern, m.message, flags=re.IGNORECASE)
            if match is None:
                continue
            t = int(match.group(1))
            started = match.group(2) == "STARTED"
            if not started:
                continue
            if t == 0 and started:
                start_time = m.timestamp
            offset = m.timestamp - start_time
            offset_minutes = int(offset.days * 24 * 60 + offset.seconds / 60)
            img_t_offset_actual[:, :, :, t] = offset_minutes
    return img_t_offset_actual


def update_with_timestamps(experiment_name, **kwargs):
    a, a_as_str = get_real_time_offsets(experiment_name, **kwargs)
    e = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    e.img_to_time_offset_actual = a_as_str
    e.save()
