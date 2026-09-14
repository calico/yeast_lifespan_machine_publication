import sys
import os
import json
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm
from django.db.models import Q

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils.threading import ResultThread
from yeast_lifespan_machine.analysis import plotting_tools
from yeast_lifespan_machine.analysis.analysis_utils.calculations import (
    minutes_per_division,
    annotate_sep_event,
)
from yeast_lifespan_machine.utils import metadata_entry
from yeast_lifespan_machine.utils.config import get_config, fluorescent_data_dir
from yeast_lifespan_machine.analysis.analysis_utils.parquet_stored_data import (
    read_parquet_experiment,
    explode_measurements_to_tabular,
    parquet_exists_in_bucket,
    bucket_parquet_uri,
    measurements_bucket,
    experiment_parquet_filename,
)
from multiprocessing.pool import Pool


config = get_config()


def load_and_preprocess_image_of_catcher(
    catcher_id, fluo_timepoints, ch_idx=1, masked=True
):
    img_tzcxy = load_image_from_catcher(catcher_id, fluo_timepoints, masked=masked)
    return preprocess_image(img_tzcxy, ch_idx=ch_idx)


def preprocess_image(img_tzcxy, ch_idx=1):
    img_tcxy = img_tzcxy[:, :, ch_idx, :, :].sum(axis=1)
    return img_tcxy


def load_image_from_lifespan(lifespan, mask=True):
    catcher = ylm.db.models.ProcessedCatcher.objects.get(id=lifespan.catcher_id)
    img = load_catcher(catcher, mask=mask)
    return img


def load_catcher(
    processedcatcher, fluo_timepoints, ch_idx=1, masked=True, crop_size=64
):
    img_tzcxy = processedcatcher.tif
    # fluo_timepoints = expected_images[catcher.position_number][0, 1:, :].max(axis=0)
    fluo_tzcxy = img_tzcxy[fluo_timepoints]
    # Load and zero pad segmentation to image size
    if masked:
        seg_mask = np.pad(
            processedcatcher.segmentation_set.first()
            .mask[fluo_timepoints]
            .max(axis=(1, 2), keepdims=True),
            (
                (0, 0),
                (0, 0),
                (0, 0),
                ((256 - 144) // 2, (256 - 144) // 2),
                ((256 - 144) // 2, (256 - 144) // 2),
            ),
            "constant",
        )
    else:
        seg_mask = np.ones_like(fluo)[:, :1, :1, :, :]

    masked_fluo = fluo_tzcxy * seg_mask
    masked_fluo += np.random.randint(1, 11, size=masked_fluo.shape, dtype="uint16")

    # Find centers of segmentations
    centers = np.array(
        [
            [np.average(indices) for indices in np.where(img_tzcxy > 0)]
            for img_tzcxy in seg_mask.squeeze()
        ]
    )
    centers = centers.round().astype("uint16")

    # crop around center of mass for each timepoint (probably a more elegant way of doing this)
    masked_fluo2 = []
    for img, (y, x) in zip(masked_fluo, centers):
        if x == 0:
            x = img.shape[-1] // 2
        if y == 0:
            y = img.shape[-2] // 2
        ymin, ymax = y - crop_size // 2, y + crop_size // 2
        xmin, xmax = x - crop_size // 2, x + crop_size // 2
        img = img[:, :, ymin:ymax, xmin:xmax]
        assert len(img.shape) == 4, f"{img.shape}, {ymin,ymax, xmin,xmax}"
        assert img.shape[-2:] == (
            crop_size,
            crop_size,
        ), f"{img.shape} -- y:{y, ymin, ymax} | x: {x, xmin, xmax}"
        masked_fluo2.append(img)

    masked_fluo = np.asarray(masked_fluo2)
    assert len(masked_fluo.shape) == 5, (
        f"CatcherID: {catcher.id} \n"
        f"FLUO    shape: {fluo.shape} \n"
        f"SEG     shape: {seg_mask.shape} \n"
        f"MASKED  shape: {masked_fluo.shape} \n"
    )
    return masked_fluo


def load_image_from_catcher(catcher_id, fluo_timepoints, ch_idx=1, masked=True):
    processedcatcher = ylm.db.models.ProcessedCatcher.objects.get(id=catcher_id)
    img_tzcxy = load_catcher(processedcatcher, fluo_timepoints, masked=masked)
    return img_tzcxy


def get_imaged_frames(catcher_id, fluo_timepoints, ch_idx):
    catcher = ylm.db.models.ProcessedCatcher.objects.get(id=catcher_id)
    frames = np.where(fluo_timepoints)[0]
    return frames


def f(dict_args):
    catcher_id = dict_args["catcher_id"]
    ch_idx = dict_args["ch_idx"]
    masked = dict_args["masked"]
    fluo_timepoints = dict_args["fluo_timepoints"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        th = ResultThread(
            target=load_and_preprocess_image_of_catcher,
            args=(catcher_id, fluo_timepoints, ch_idx, masked),
        ).start()
        img_tcxy = th.get_result()
        th = ResultThread(
            target=get_imaged_frames, args=(catcher_id, fluo_timepoints, ch_idx)
        ).start()
        frames = th.get_result()
    return [
        {
            "catcher_id": int(catcher_id),
            "frame": frame,
            f'img_1_{"masked" if masked else "unmasked"}': i[
                0
            ],  ## this is why it has to be a slice
            # f'img_2_{"masked" if masked else "unmasked"}': i[1]
        }
        for i, frame in zip(img_tcxy, frames)
    ]


def get_it_as_dict_arg(experiment_name, ch_idx, masked, catcher_filters=None):
    if catcher_filters is None:
        catcher_filters = {}

    expected_images = (
        ResultThread(
            target=lambda: ylm.db.models.ExperimentConfig.objects.get(
                name=experiment_name
            ).get_img_to_bool()
        )
        .start()
        .get_result()
    )
    it = (
        ResultThread(
            target=lambda: list(
                ylm.db.models.ProcessedCatcher.objects.filter(
                    experiment__name=experiment_name, **catcher_filters
                ).values_list("id", "position_number")
            )
        )
        .start()
        .get_result()
    )
    list_of_args = []
    for catcher_id, pos_num in it:
        list_of_args.append(
            {
                "catcher_id": catcher_id,
                "ch_idx": ch_idx,
                "masked": masked,
                "fluo_timepoints": expected_images[pos_num][0, ch_idx, :].max(axis=0),
            }
        )
    return list_of_args


def multiprocessing_save_pickle_file(f, it, path, num_processors=14, chunksize=16):
    results = []
    with Pool(num_processors) as p:
        res = p.imap(f, it, chunksize=chunksize)
        for count, r in enumerate(tqdm(res, total=len(it))):
            results += r
    catcher_fluor_data = pd.DataFrame(results)
    catcher_fluor_data.to_pickle(path)

    return catcher_fluor_data


def multiprocessing_save_parquet_file(f, it, path, num_processors=14, chunksize=16):
    results = []
    with Pool(num_processors) as p:
        res = p.imap(f, it, chunksize=chunksize)
        for count, r in enumerate(tqdm(res, total=len(it))):
            results += r
    catcher_fluor_data = pd.DataFrame(results)

    # flatten img arrays in order to be saved as a parquet file
    flattened_df = flatten_img(catcher_fluor_data)

    flattened_df.to_parquet(path)

    return flattened_df


def load_processed_lifespans(
    experiment_name, microfluidic_channel_filters=None, lifespan_filters=None,
):
    """
    experiment_name <str>
    microfluidic_channel_filters <dict> -- passed to `plotting_tools.get_results_as_df`
        for filtering which channels in the experiment you want.
        example: `{'channel_number__in':[1]}`
    lifespan_filters <dict> -- passed to `plotting_tools.get_results_as_df`
        for filtering which lifespans you want.
        example: `{'catcher__strain__name__in':['WT', 'mutant']}`
    filter_to_fluorescent_frames <bool> -- whether to filter lifespans to only include frames with fluorescence data
    """

    if microfluidic_channel_filters is None:
        microfluidic_channel_filters = {}

    microfluidic_channels = ylm.db.models.ChannelLayout.objects.filter(
        device_layout__experiment__name=experiment_name, **microfluidic_channel_filters
    ).values_list("channel_number", flat=True)

    exp = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    expected_images = exp.get_img_to_bool()
    expected_images = expected_images[:, :, :, :]

    if lifespan_filters is None:
        lifespan_filters = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lifespans = plotting_tools.filter_by_best(
            plotting_tools.get_results_as_df(
                Q(score__gte=0.50) | Q(score__lt=0),
                catcher__experiment__name=experiment_name,
                catcher__channel__channel_number__in=microfluidic_channels,
                **lifespan_filters,
            )
        )
    lifespans["age_at_frame"] = lifespans["age_at_frame"].apply(json.loads)

    processed_lifespans = []
    cols = [
        "id",
        "catcher_id",
        "tls",
        "bud_cnt",
        "frame_start",
        "frame_stop",
        "event_type",
        "mode_of_death_prediction",
        "strain",
        "position_number",
        "channel",
        "age_at_frame",
    ]
    for r, row in lifespans[cols].iterrows():
        try:
            fluo = expected_images[row.position_number][0, 1:, :].max(axis=0)  # p z c t
        except ValueError:
            fluo = expected_images[row.position_number][0, :1, :].max(axis=0)  # p z c t
        fluo = np.where(fluo)[0]
        vals = dict(row)
        age_at_frame = vals.pop("age_at_frame")
        for frame in range(row.frame_start, row.frame_stop):
            age = age_at_frame[frame - row.frame_start]
            vals.update(
                frame=frame, 
                age=age_at_frame[frame - row.frame_start],
                fluorescent_frame=frame in fluo
            )
            processed_lifespans.append(dict(vals))
    processed_lifespans = pd.DataFrame(processed_lifespans)
    processed_lifespans["experiment_name"] = experiment_name
    return processed_lifespans


def load_all_datasets(df):
    """
    takes a df with experiment names and pickle file paths,
    returns a single df with lifespans and fluorescence data from all experiments
    """
    df_col_names = list(df.columns)
    if "experiment_name" not in df_col_names:
        print("need to specify experiment_name in df")
    elif "path_to_pkl_file" not in df_col_names:
        print("need to specify path_to_pkl_file in df")

    all_datasets = []

    for r, row in tqdm(df.iterrows()):
        experiment_name = row.experiment_name
        path_to_pkl_file = row.path_to_pkl_file
        dataset = load_dataset(experiment_name, path_to_pkl_file)
        all_datasets.append(dataset)

    all_datasets = pd.concat(all_datasets)

    return all_datasets


def load_dataset(experiment_name, path):
    """
    takes an experiment_name and path_to_pkl_file and returns lifespan and fluorescence dataframe

    - experiment_name <str> -- db name of experiment
    - path_to_pkl_file <str> -- pkl file path
    """
    lifespans = (
        ResultThread(target=lambda: load_processed_lifespans(experiment_name))
        .start()
        .get_result()
    )

    if path.endswith(".pkl"):
        dataset = pd.read_pickle(path)
    elif path.endswith(".parquet"):
        dataset = read_parquet_to_df(path)

    dataset = dataset.merge(lifespans, on=["catcher_id", "frame"])
    times = (
        ResultThread(
            target=lambda: ylm.db.models.ExperimentConfig.objects.get(
                name=experiment_name
            ).get_img_to_time_offset_actual()
        )
        .start()
        .get_result()
    )
    len_t = times.shape[-1]
    frame_time_records = (
        pd.DataFrame(times.max(axis=(1, 2)))
        .reset_index()
        .melt(id_vars="index", value_vars=list(range(len_t)))
        .rename(
            columns={
                "index": "position_number",
                "variable": "frame",
                "value": "minutes",
            }
        )
    )
    dataset = (
        dataset.merge(frame_time_records, on=["frame", "position_number"])
        .merge(
            frame_time_records,
            left_on=["position_number", "frame_start"],
            right_on=["position_number", "frame"],
            suffixes=(["_at_frame", "_at_start"]),
        )
        .drop("frame_at_start", axis=1)
    )
    dataset = (
        dataset.assign(age_minutes=dataset.minutes_at_frame - dataset.minutes_at_start)
        .drop("minutes_at_frame", axis=1)
        .drop("minutes_at_start", axis=1)
        .rename(columns={"frame_at_frame": "frame"})
    )
    dataset = dataset.assign(experiment_name=experiment_name)

    print("Dataset Loaded")

    for col_name in dataset.columns:
        if col_name.startswith("img_"):
            c_index = int(col_name.split("_")[1])
            c_name = _get_simple_imaging_channel_name(experiment_name, c_index)
            dataset[f"p95_{c_name.lower()}"] = dataset[col_name].apply(
                lambda img: np.nanpercentile(
                    np.where(
                        img > 75, img, np.nan  # mask values outside of segmented cells
                    ),
                    95,
                )
            )
            dataset[f"seg_mean_{c_name.lower()}"] = dataset[col_name].apply(
                lambda img: np.nanmean(np.where(img > 75, img, np.nan))
            )
    print("Statistics calculated")
    return dataset


def _get_simple_imaging_channel_name(experiment_name, c_index):
    """returns a simple channel name (i.e. GFP, RFP, etc)"""
    exp = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    c_name = exp.experimentimagingchannel_set.get(
        c_index=c_index
    ).imaging_channel.type.name
    return c_name


def read_parquet_to_df(path_to_parquet_file):
    parquet_df = pd.read_parquet(path_to_parquet_file)
    for col_name in parquet_df.columns:
        if col_name.endswith("masked"):
            img_idx = col_name.split("masked")[0]
            shape_col = f"{img_idx}shape"

            parquet_df[col_name] = parquet_df[col_name].apply(lambda i: np.asarray(i))

            parquet_df[col_name] = parquet_df[[col_name, shape_col]].apply(
                lambda r: r[col_name].reshape(tuple(r[shape_col])), axis=1
            )
    drop_cols = []
    for col_name in parquet_df.columns:
        if col_name.endswith("shape"):
            drop_cols.append(col_name)
    parquet_df = parquet_df.drop(labels=drop_cols, axis=1)
    return parquet_df


def flatten_img(df):
    for col_name in df.columns:
        if col_name.startswith("img_"):
            ch_idx_int = int(col_name.split("_")[1])
            df[f"img_{ch_idx_int}_shape"] = df[col_name].apply(lambda i: i.shape)
            df[col_name] = df[col_name].apply(lambda i: i.ravel().tolist())
    return df


def pkl_to_parquet(pkl_path, parquet_path=None, open_df=False):
    pkl_df = pd.read_pickle(pkl_path)
    flatten_df = flatten_img(pkl_df)
    if parquet_path is None:
        new_path = pkl_path.split(".pkl")[0] + ".parquet"
    else:
        new_path = parquet_path
    parquet_df = flatten_df.to_parquet(new_path)
    if open_df:
        parquet_df = read_parquet_to_df(new_path)
    print(f"parquet file saved to {new_path}")
    return parquet_df


def get_microfluidic_channels(experiment_name, microfluidic_channel_filters=None):
    """
    Returns a list of microfluidic channels run in the experiment

    experiment_name <str>
    microfluidic_channel_filters <dict> an option to provide kwargs
    """
    if microfluidic_channel_filters is None:
        microfluidic_channel_filters = {}

    microfluidic_channels = ylm.db.models.ChannelLayout.objects.filter(
        device_layout__experiment__name=experiment_name, **microfluidic_channel_filters
    ).values_list("channel_number", flat=True)
    return microfluidic_channels


def processing_fluorescent_frames_of_lifespans(
    experiment_name,
    ch_idx=slice(1, None),
    masked=True,
    microfluidic_channel_filters=None,
    root_dir=None,
):
    """
    Processes the fluorescent-imaged frames from every lifespan in an experiment.
    For every microfluidic channel run, returns a pandas dataframe with columns
        ['catcher_id', 'frame', 'img_X_masked', 'img_X_shape']
        that is then saved as a parquet file.
    Returns N number of parquet files for N number of microfluidic channels run.
    These dataframes can be loaded using `load_experiment_processed_datasets()`.

    experiment_name <str>
    ch_idx <slice> fluorescent channels of the experiment
    masked <bool>
    microfluidic_channel_filters <dict> an option to provide kwargs
    root_dir <str>
    """
    if root_dir is None:
        root_dir = config.get("PROCESSOR_PIPELINE_RESULTS_DIR")

    microfluidic_channels = get_microfluidic_channels(
        experiment_name=experiment_name,
        microfluidic_channel_filters=microfluidic_channel_filters,
    )

    for ch in microfluidic_channels:
        it_single_ch = get_it_as_dict_arg(
            experiment_name=experiment_name,
            ch_idx=ch_idx,
            masked=masked,
            catcher_filters={"channel__channel_number": ch},
        )

        multiprocessing_save_parquet_file(
            f,
            it_single_ch,
            path=os.path.join(
                root_dir,
                experiment_name,
                f"{'masked' if masked else 'unmasked'}_channel{ch}.parquet",
            ),
        )


def load_experiment_processed_datasets(
    experiment_name,
    microfluidic_channel_filters=None,
    masked=True,
    root_dir=None,
):
    """
    Loads fluorescent-imaged frames from every lifespan in an experiment.
    Returns a single dataframe with columns
        ['catcher_id', 'frame', 'img_1_masked', 'id', 'tls', 'bud_cnt',
       'frame_start', 'frame_stop', 'event_type', 'mode_of_death_prediction',
       'strain', 'position_number', 'channel', 'age', 'age_minutes',
       'experiment_name', 'p95_gfp', 'seg_mean_gfp']
    Fluorescent lifespan data can be plotted using the `plot_heatmaps` module.

    experiment_name <str>
    microfluidic_channel_filters <dict> an option to provide kwargs
    masked <bool>
    root_dir <str>
    """
    if microfluidic_channel_filters is None:
        microfluidic_channel_filters = {}
    if root_dir is None:
        root_dir = config.get("PROCESSOR_PIPELINE_RESULTS_DIR")

    microfluidic_channels = get_microfluidic_channels(
        experiment_name=experiment_name,
        microfluidic_channel_filters=microfluidic_channel_filters,
    )

    all_datasets = []
    for ch in microfluidic_channels:
        path = os.path.join(
            root_dir,
            experiment_name,
            f"{'masked' if masked else 'unmasked'}_channel{ch}.parquet",
        )
        single_ch_dataset = load_dataset(experiment_name, path)
        all_datasets.append(single_ch_dataset)

    return pd.concat(all_datasets)


def load_dask_processed_fluorescent_dataset(
    experiment_name,
    lifespan_filters=None,
    microfluidic_channel_filters=None,
    data_path=None,
    catcher_path=None,
    filter_to_fluorescent_frames=True,
    version=None,
):
    """
    Loads a dask processed fluorescent dataset for a given experiment.
    experiment_name <str> -- name of the experiment in the database
    lifespan_filters <dict> -- filters for lifespans.
        These end up being passed to `plotting_tools.get_results_as_df()`
        See that documentation for more details on how to used these filters.
    microfluidic_channel_filters <dict> -- filters for microfluidic channels
        This is slightly more efficient that filtering through the lifespan filters.
        These are used to query the MicrofluidicChannel objects in the database.
        See django documentation for more details on how to use these filters.
    data_path <str> -- path to the fluorescent data file (.npy or .parquet)
        defaults to shared location
    catcher_path <str> -- path to the catcher_ids.npy file (not needed for .parquet files)
        defaults to shared location
    version <str> -- optional parquet version label. When None (default) the
        primary ``<exp>.parquet`` is loaded (locally or from the bucket); pass a
        label to load an alternative ``<exp>.<version>.parquet``. Ignored when
        an explicit ``data_path`` is given.
    """
    print(f"Loading fluorescent dataset for experiment: {experiment_name}")

    # Get experiment info from database
    print("  1/5 Fetching experiment info from database...")
    e = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    imgaging_channels = e.get_img_names()
    print(f"      Found {len(imgaging_channels)} imaging channels: {[ch[1] for ch in imgaging_channels]}")

    # Load lifespans and add age at frames
    print("  2/5 Loading lifespans from database...")
    lifespans = load_processed_lifespans(
        experiment_name=experiment_name,
        microfluidic_channel_filters=microfluidic_channel_filters,
        lifespan_filters=lifespan_filters,
    )
    print(f"      Loaded {len(lifespans)} lifespan records")

    print("  3/5 Adding age information to lifespans...")
    lifespans = add_age_at_frames(experiment_name, lifespans)
    print(f"      Age info added")
    # Get data path
    print("  4/5 Finding fluorescent data file...")
    config = get_config()
    if data_path is None:
        root_dir = config.get("PROCESSOR_PIPELINE_RESULTS_DIR")
        parquet_name = experiment_parquet_filename(experiment_name, version=version)
        # 1. Prefer a local parquet file (version-aware; None -> <exp>.parquet).
        #    Look in the dedicated fluorescent_data dir first (the default
        #    location), then fall back to the legacy processed_data dir. Files
        #    live under <dir>/<experiment_name>/<experiment_name>.parquet.
        local_candidates = [
            os.path.join(fluorescent_data_dir(), experiment_name, parquet_name),
            os.path.join(root_dir, experiment_name, parquet_name),
        ]
        local_parquet = next(
            (p for p in local_candidates if os.path.exists(p)), None
        )
        if local_parquet is not None:
            data_path = local_parquet
        else:
            # 2. Not local -- look in the GCS measurements bucket and, if found,
            #    read it directly from GCS (no local copy is made).
            gcs_uri = None
            try:
                if parquet_exists_in_bucket(experiment_name, version=version):
                    gcs_uri = bucket_parquet_uri(experiment_name, version=version)
                    print(f"      Parquet not found locally; reading directly from {gcs_uri}")
            except Exception as ex:
                # Missing credentials / bucket access shouldn't be fatal if the
                # data is available locally as numpy -- fall through to that.
                print(
                    f"      GCS lookup for {experiment_name} failed ({ex}); "
                    f"falling back to local NumPy files"
                )
            if gcs_uri is not None:
                data_path = gcs_uri
            elif version is not None:
                # A specific version was requested but no matching parquet was
                # found. The .npy fallback is unversioned, so silently returning
                # it would be the wrong data -- fail loudly instead.
                raise FileNotFoundError(
                    f"No parquet found for {experiment_name} version "
                    f"'{version}' locally ({', '.join(local_candidates)}) or in "
                    f"gs://{measurements_bucket()}."
                )
            else:
                # 3. Fall back to numpy files.
                data_path = os.path.join(
                    root_dir, experiment_name, f"{experiment_name}.mean.max.95.npy"
                )
                if not os.path.exists(data_path):
                    data_path = os.path.join(
                        root_dir, experiment_name, f"{experiment_name}.mean.max.95.size.npy"
                    )
                    if not os.path.exists(data_path):
                        raise FileNotFoundError(
                            f"No data file found for {experiment_name} in {root_dir} "
                            f"or in gs://{measurements_bucket()}"
                        )

    print(f"      Using data file: {data_path}")

    # Check if we're loading from parquet or numpy
    if data_path.endswith('.parquet'):
        # Load from parquet file
        print("      Loading data from Parquet file...")
        unique_catcher_ids = lifespans.catcher_id.unique().tolist()
        print(f"      Reading {len(unique_catcher_ids)} unique catchers from parquet...")
        parquet_data = read_parquet_experiment(data_path, catcher_id=unique_catcher_ids)

        # Get channel and measurement info from parquet metadata
        stats_list = parquet_data.iloc[0]['measurements']
        print(f"      Measurements available: {stats_list}")

        # Filter lifespans to only include catchers in the parquet file
        lifespans = lifespans[lifespans.catcher_id.isin(parquet_data.catcher_id.values)]

        # Add fluorescent data to lifespans df using vectorized operations
        print("  5/5 Converting parquet data to tabular format...")
        tabular_data = explode_measurements_to_tabular(parquet_data)

        # Sum over Z dimension (aggregate by catcher_id, frame, channel)
        print("      Aggregating over Z dimension...")
        tabular_data = tabular_data.groupby(['catcher_id', 't', 'channel'], as_index=False)[stats_list].sum()

        # Pivot to wide format with channel_measurement columns
        print("      Pivoting to wide format...")
        pivot_dfs = []
        for stat in stats_list:
            stat_pivot = tabular_data.pivot(
                index=['catcher_id', 't'],
                columns='channel',
                values=stat
            )
            # Rename columns to channel_stat
            stat_pivot.columns = [f"{col}_{stat}" for col in stat_pivot.columns]
            pivot_dfs.append(stat_pivot)

        # Concatenate all the pivoted stats
        wide_data = pd.concat(pivot_dfs, axis=1).reset_index()

        # Rename 't' to 'frame' to match lifespans
        wide_data = wide_data.rename(columns={'t': 'frame'})

        # Merge with lifespans
        print("      Merging with lifespans...")
        lifespans = lifespans.merge(wide_data, on=['catcher_id', 'frame'], how='left')
        print(f"      ✓ All measurements added")
    else:
        # Load from numpy files (existing logic)
        print("      Loading data from NumPy files...")
        if catcher_path is None:
            catcher_path = (
                data_path.replace(".mean.max.95.npy", "").replace(
                    ".mean.max.95.size.npy", ""
                )
                + ".catcher_ids.npy"
            )
            if not os.path.exists(catcher_path):
                raise FileNotFoundError(
                    f"catcher_ids.npy not found at {catcher_path}. "
                    "Please provide the correct path to the catcher_ids.npy file."
                )
        print(f"      Loading array from {os.path.basename(data_path)}...")
        # Load dask processed fluorescent data numpy array
        data = np.load(data_path)
        catcher_ids = np.load(catcher_path)
        print(f"      Data shape: {data.shape}, {len(catcher_ids)} catchers")
        # Add fluorescent data to lifespans df
        if data.shape[-1] == 3:
            stats_list = ["mean", "max", "95"]
        elif data.shape[-1] == 4:
            stats_list = ["mean", "max", "95", "size"]
        print(f"      Measurements available: {stats_list}")
        lifespans = lifespans[lifespans.catcher_id.isin(catcher_ids)]
        catcher_idxs = [(catcher_ids == c).argmax() for c in lifespans.catcher_id.values]
        print("  5/5 Adding fluorescent measurements to lifespans...")
        for ch_idx, ch_name in imgaging_channels:
            for stat_idx, stat_name in enumerate(stats_list):
                dat = data[[catcher_idxs], [lifespans.frame.values]]
                dat = dat.squeeze(axis=(0, 2))
                lifespans[f"{ch_name}_{stat_name}"] = dat[:, ch_idx, stat_idx]
                print(f"      Added {ch_name}_{stat_name}")

    if filter_to_fluorescent_frames:
        print(f"  Filtering to fluorescent frames only...")
        lifespans = lifespans[lifespans.fluorescent_frame]
        print(f"      {len(lifespans)} records after filtering")
    else:
        print(f"  Keeping all frames, setting non-fluorescent values to NaN...")
        ## if not filtering to fluorescent frame, we should replace the 0s in
        ## the fluorescent stat columns with nans since those values are not meaningful
        for ch_idx, ch_name in imgaging_channels:
            if ch_name == 'BF':
                continue
            for stat_idx, stat_name in enumerate(stats_list):
                lifespans.loc[~lifespans.fluorescent_frame, f"{ch_name}_{stat_name}"] = np.nan

    print(f"\n✓ Dataset loaded successfully! Final shape: {lifespans.shape}")
    return lifespans


def add_age_at_frames(experiment_name, dataset):
    """
    Adds age-related information to the dataset based on the experiment's frame times.

    Required input columns
    ----------------------
    The input ``dataset`` must contain the following columns (produced by
    ``load_processed_lifespans()``):

    * ``id``               — unique lifespan identifier
    * ``frame``            — frame number
    * ``frame_start``      — first frame of the lifespan
    * ``tls``              — time of last (replicative) division in hours
    * ``position_number``  — microscope position, used to look up frame times

    New columns added
    -----------------
    * ``age_minutes``          — cell age in minutes at each frame
    * ``age_divisions``        — cell age in divisions at each frame (alias of ``age``)
    * ``tls_minutes``          — total lifespan duration in minutes
    * ``rls``                  — replicative lifespan (max ``age_divisions`` per cell)
    * ``fraction_rls``         — ``age_divisions / rls``
    * ``fraction_tls``         — ``age_minutes / tls_minutes``
    * ``minutes_remaining``    — ``tls_minutes - age_minutes``
    * ``divisions_remaining``  — ``rls - age_divisions``
    * ``minutes_per_division`` — time (minutes) to complete the current division
    * ``sep_detected``         — whether the SEP event was detected for that cell
    * ``sep_age_minutes``      — cell age in minutes at SEP onset
    * ``sep_age_divisions``    — cell age in divisions at SEP onset

    Returns
    -------
    pd.DataFrame
        Copy of ``dataset`` with all new columns appended.
    """
    dataset = dataset.copy()
    times = ylm.db.models.ExperimentConfig.objects.get(
        name=experiment_name
    ).get_img_to_time_offset_actual()
    len_t = times.shape[-1]
    frame_time_records = (
        pd.DataFrame(times.max(axis=(1, 2)))
        .reset_index()
        .melt(id_vars="index", value_vars=list(range(len_t)))
        .rename(
            columns={
                "index": "position_number",
                "variable": "frame",
                "value": "minutes",
            }
        )
    )
    frame_time_records["frame"] = frame_time_records["frame"].astype(int)
    dataset = (
        dataset.merge(frame_time_records, on=["frame", "position_number"])
        .merge(
            frame_time_records,
            left_on=["position_number", "frame_start"],
            right_on=["position_number", "frame"],
            suffixes=(["_at_frame", "_at_start"]),
        )
        .drop("frame_at_start", axis=1)
    )
    dataset = (
        dataset.assign(age_minutes=dataset.minutes_at_frame - dataset.minutes_at_start)
        .drop("minutes_at_frame", axis=1)
        .drop("minutes_at_start", axis=1)
        .rename(columns={"frame_at_frame": "frame"})
    )
    dataset['age_divisions'] = dataset['age']
    dataset = dataset.sort_values(['id', 'age_minutes'])
    dataset['minutes_per_division'] = (
        dataset.groupby('id', group_keys=False)
        .apply(lambda g: pd.Series(
            minutes_per_division(
                g['age_divisions'].values,
                g['age_minutes'].values,
                per_row=True,
            ),
            index=g.index,
        ))
    )
    dataset['tls_minutes'] = dataset['tls'] * 60
    dataset['rls'] = dataset.id.map(dataset.groupby('id').age_divisions.max().to_dict())
    dataset['fraction_rls'] = dataset['age_divisions'] / dataset['rls']
    dataset['fraction_tls'] = dataset['age_minutes'] / dataset['tls_minutes']
    dataset['minutes_remaining'] = dataset['tls_minutes'] - dataset['age_minutes']
    dataset['divisions_remaining'] = dataset['rls'] - dataset['age_divisions']
    dataset = annotate_sep_event(dataset)
    return dataset
