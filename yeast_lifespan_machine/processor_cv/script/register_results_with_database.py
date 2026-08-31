import argparse
import json
import os
import shutil

from django.db.transaction import atomic
import numpy as np
import pandas as pd

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import config
from yeast_lifespan_machine.analysis import mode_of_death
from yeast_lifespan_machine.analysis.processor_pipeline import update_t_offsets

DEFAULTS = config.CONFIG


def register_results_with_database(results_df, cv_model_version):
    cv_model = ylm.db.models.ComputerVisionModel.objects.get(
        name="lifespan_prediction_model", version=cv_model_version
    )
    ## Check if the results_df has the catcher__id column, if not add it
    ## from the sample_id column:
    if "catcher__id" not in results_df.columns:
        results_df["catcher__id"] = results_df.sample_id.str.replace(".jpg", "").astype(
            int
        )
    ## Check if these catchers are already in the database
    expected_cols = ["id", "catcher__id", "z", "c", "frame_start", "frame_stop"]
    already_entered = pd.DataFrame(
        list(
            ylm.db.models.LifespanPrediction.objects.filter(
                cv_model_used=cv_model, catcher__id__in=results_df.catcher__id.values
            ).values(*expected_cols)
        )
    )
    if already_entered.empty:
        already_entered = pd.DataFrame(columns=expected_cols)
    already_entered = already_entered.rename(
        columns={"frame_start": "start", "frame_stop": "end"}
    )
    # 1. Remove rows that are already in database
    merge_on = ["catcher__id", "z", "c", "start", "end"]
    results_df = results_df.merge(
        already_entered, on=merge_on, how="left", indicator=True
    )
    results_df["already_entered"] = results_df["_merge"] == "both"

    # 2. Add the results to the database
    MAX_CHUNK_SIZE = 10000
    lifespan_ids_added = []
    lifespans_to_add = []
    count = 0
    to_enter = results_df[~results_df.already_entered]

    for idx, (i, row) in enumerate(to_enter.iterrows()):
        result = ylm.db.models.LifespanPrediction(
            frame_start=row["start"],
            frame_stop=row["end"],
            bud_cnt=int(row["bud_cnt"]),
            score=row["score"],
            event_type=row["event_type"],
            c=row.get("c", 0),
            z=row.get("z", 0),
            cv_model_used=cv_model,
        )
        result.catcher_id = row["catcher__id"]
        lifespans_to_add.append(result)
        if (len(lifespans_to_add) >= MAX_CHUNK_SIZE) | (idx == len(to_enter) - 1):
            print("Will add a chunk of results to the database")
            lifespans_to_add = ylm.db.models.LifespanPrediction.objects.bulk_create(
                lifespans_to_add
            )
            lifespan_ids_added.extend([r.id for r in lifespans_to_add])
            count += len(lifespans_to_add)
            lifespans_to_add = []
    print(
        f"Added {count} results to the database. ({results_df.already_entered.sum()} were already in the database)"
    )
    # 3. Return the ids of the lifespans added
    lifespans_ids_in_chunk = lifespan_ids_added + list(
        results_df[results_df.already_entered].id.values
    )
    return lifespans_ids_in_chunk


@atomic
def add_age_at_frames(bud_cnt_hdf_path):
    ## Load the bud_cnts from the hdf file and parse the index
    bud_cnts = pd.read_hdf(bud_cnt_hdf_path)
    bud_cnts = bud_cnts.reset_index()
    bud_cnts[["img", "z", "c"]] = bud_cnts["index"].str.split(":::", expand=True)
    bud_cnts["catcher__id"] = bud_cnts["img"].str.replace(".jpg", "").astype(int)
    bud_cnts["z"] = bud_cnts["z"].astype(int)
    bud_cnts["c"] = bud_cnts["c"].astype(int)
    bud_cnts = bud_cnts.drop(columns=["index", "img"])
    ## Get the predictions that need to be updated
    predictions = ylm.db.models.LifespanPrediction.objects.filter(
        catcher__id__in=bud_cnts["catcher__id"].values
    )
    ## TODO: filter to just id,z,c that are in the bud_cnts
    count = 0
    bud_cnts = bud_cnts.set_index(["catcher__id", "z", "c"])
    for p in predictions:
        cropped = list(
            bud_cnts.loc[p.catcher_id, p.z, p.c][p.frame_start : p.frame_stop]
        )
        zeroed = [c - cropped[0] for c in cropped]
        rounded = [float(np.around(t, 1)) for t in list(zeroed)]
        p.age_at_frame = json.dumps(rounded)
        p.save()
        count += 1
    print(f"Added age at frames for {count} predictions")
    print("Done", flush=True)


def _rename_segmentations_locally(
    segmentations,
    seg_model_version=0.1,
):
    """Copy each raw segmentation TIF to a versioned name and return {id: path}.

    Mirrors the old cloud path's rename step but keeps everything local — the
    registered ``path`` is the local versioned TIF (no GCS upload).
    """
    assert isinstance(segmentations, list), "segmentations must be a list"
    new_segmentations = {}
    for path in segmentations:
        directory, filename = os.path.split(path)
        catcher_id = filename[:-4]
        new_path = os.path.join(directory, f"SEGv{seg_model_version}.{catcher_id}.tif")
        shutil.copy2(path, new_path)
        new_segmentations[catcher_id] = new_path
    return new_segmentations


def register_segmentations(
    predictions_dir="predictions",
    segmentation_model_version=0.1,
):
    segmentation_dir = os.path.join(
        predictions_dir,
        "segmentations",
    )
    segmentation_tifs = [f for f in os.listdir(segmentation_dir) if f.endswith(".tif")]
    segmentation_stacks = [f for f in segmentation_tifs if "c0" not in f]
    ## Filter out ones that start with f"SEGv{segmentation_model_version}"
    segmentation_stacks = [
        f
        for f in segmentation_stacks
        if not f.startswith(f"SEGv{segmentation_model_version}")
    ]
    segmetation_paths = [os.path.join(segmentation_dir, f) for f in segmentation_stacks]
    id2path = _rename_segmentations_locally(
        segmetation_paths,
        seg_model_version=segmentation_model_version,
    )
    print(f"Prepared {len(id2path)} local segmentations")
    cv_model = ylm.db.models.ComputerVisionModel.objects.get(
        name="segmentation_model", version=segmentation_model_version
    )
    previously_registered = pd.DataFrame(
        list(
            ylm.db.models.Segmentation.objects.filter(
                cv_model_used=cv_model, catcher_id__in=id2path.keys()
            ).values("catcher_id", "path")
        )
    )
    if previously_registered.empty:
        previously_registered = pd.DataFrame(columns=["catcher_id", "path"])
    previously_registered = previously_registered.set_index("catcher_id")
    to_add = []
    MAX_CHUNK_SIZE = 10000
    count = 0
    for idx, (catcher_id, seg_path) in enumerate(id2path.items()):
        exists = (
            (previously_registered.index == int(catcher_id))
            & (previously_registered.path == seg_path)
        ).any()
        if exists:
            continue
        segmentation_obj = ylm.db.models.Segmentation(
            path=seg_path, cv_model_used=cv_model, catcher_id=catcher_id
        )
        to_add.append(segmentation_obj)
        count += 1
        if (len(to_add) >= MAX_CHUNK_SIZE) | (idx == len(id2path) - 1):
            ylm.db.models.Segmentation.objects.bulk_create(to_add)
            to_add = []
    print(f"Added {count} segmentations to the database")


def register_mode_of_death(
    experiment_name=None,
    results_path=None,
    predictions_dir="predictions",
    filters=None,
    mode_of_death_model_version=1.0,
):
    """Register the mode of death predictions.
    args:
        `experiment_name`<str> -- name of the experiment
        `results_path`<str> | deprecated delete this!!
        `predictions_dir`<str> | folder where to find mode-of-death predictions
        `filters` <dict> | filters used to filter lifespan predictions results on.


    This method should be updated in the register_results_with_database module to accept
    the `filters` argument.
    """
    if filters is None:
        filters = {}
    cv_model = ylm.db.models.ComputerVisionModel.objects.get(
        name="mode_of_death",
        version=mode_of_death_model_version,
    )
    ## Load the mode of death predictions from the local file
    mode_of_death_predictions = mode_of_death.load_predictions_from_file(
        experiment_name=experiment_name,
        predictions_dir=predictions_dir,
        results_path=results_path,
    )
    mode_of_death_predictions["catcher_id"] = (
        mode_of_death_predictions.sample_id.str.replace(".jpg", "").astype(int)
    )
    ## Get the lifespan predictions that need to be updated (exclude those that already have mode of death registered)
    cols = ["id", "catcher__id", "z", "c", "frame_start", "frame_stop", "event_type"]
    registered_results = pd.DataFrame(
        list(
            ylm.db.models.LifespanPrediction.objects.filter(
                catcher__id__in=mode_of_death_predictions["catcher_id"].values
            )
            # Exclude those that already have mode of death registered
            .exclude(modeofdeathprediction__cv_model_used=cv_model).values(*cols)
        )
    )
    if registered_results.empty:
        registered_results = pd.DataFrame(columns=cols)
    registered_results = registered_results.rename(
        columns={"catcher__id": "catcher_id"}
    )
    ## Merge the predictions with the registered results
    cols = [
        "catcher_id",
        "z",
        "c",
        "mode1_prob",
        "mode2_prob",
        "predicted_mode",
        "frame_start",
        "frame_stop",
    ]
    df = registered_results.merge(
        mode_of_death_predictions[cols],
        on=["catcher_id", "z", "c", "frame_start", "frame_stop"],
        how="left",
    )
    df = df[~(df.event_type == "w")]
    df["class"] = df["mode2_prob"].apply(mode_of_death.classify_death_mode)
    ## Loop over the rows to add them into the database
    ## This got a little complicated so that each batch to add
    ## did not exceed 10k (would results in timeout errors).
    to_add, added = [], 0
    for r, row in df.iterrows():
        if pd.isnull(row["mode2_prob"]):
            continue  # only add rows that had a mode2 probability
        if row["event_type"] not in ["w", "x", "wx"]:
            continue  ## only add rows with events (`e` are excluded)
        to_add.append(
            ylm.db.models.ModeOfDeathPrediction(
                lifespanprediction_id=row["id"],
                cv_model_used_id=cv_model.id,
                mode2_probability=row["mode2_prob"],
                predicted_class=row["class"],
            )
        )
        if len(to_add) > 10000:
            added += len(
                ylm.db.models.ModeOfDeathPrediction.objects.bulk_create(to_add)
            )
            to_add = []
    added += len(ylm.db.models.ModeOfDeathPrediction.objects.bulk_create(to_add))
    print(f"Added {added} mode of death predictions")
    return added


def mark_experiment_as_processed(experiment_name):
    exp_config = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    exp_config.processed = True
    exp_config.save()


opts = argparse.ArgumentParser(
    description="For registering prediction results with the database"
)

opts.add_argument("-experiment_name", type=str, default=None, help="Experiment Name")

opts.add_argument(
    "-path_to_results_csv",
    type=str,
    default=None,
    help="Full path to results csv file (optional if " "experiment_name is provided)",
)

opts.add_argument(
    "-cv_model_version",
    type=float,
    default=0.1,
    help="version number of the lifespan_prediction_model used to make "
    "these predictions.",
)
opts.add_argument(
    "-mode_of_death_model_version",
    type=float,
    default=1.0,
    help="version number of the mode_of_death model used to make " "these predictions.",
)
opts.add_argument(
    "-path_to_mod_results_csv",
    type=str,
    default=None,
    help="Path to the mode of death results csv file",
)
opts.add_argument(
    "-segmentation_model_version",
    type=float,
    default=0.1,
    help="version number of the segmentation_model used to make " "these predictions.",
)

opts.add_argument(
    "-predictions_dir",
    type=str,
    default=None,
    help="relative (from processed experiment dir) path to predictions folder",
)

opts.add_argument(
    "-verbose", action="store_true", help="Turn on progress print statements"
)


def main():
    args = opts.parse_args()
    assert args.experiment_name is not None, "Please provide an experiment name!"
    if args.predictions_dir is None:
        args.predictions_dir = f"prediction_v{args.cv_model_version}"
    if args.path_to_results_csv is None:
        args.path_to_results_csv = os.path.join(
            DEFAULTS.get("PROCESSOR_PIPELINE_RESULTS_DIR"),
            args.experiment_name,
            args.predictions_dir,
            "result.csv",
        )
    if not os.path.exists(args.path_to_results_csv):
        raise FileExistsError(
            f"Unable to find results file at:{args.path_to_results_csv}"
        )
    ids_for_chunk = register_results_with_database(
        pd.read_csv(args.path_to_results_csv),
        args.cv_model_version,
    )
    hdf_path = os.path.join(args.predictions_dir, "bud_cnt.hdf5")
    add_age_at_frames(hdf_path)
    ylm.db.models.db.close_old_connections()

    register_segmentations(
        predictions_dir=args.predictions_dir,
        segmentation_model_version=args.segmentation_model_version,
    )
    ylm.db.models.db.close_old_connections()

    register_mode_of_death(
        args.experiment_name,
        predictions_dir=args.predictions_dir,
        mode_of_death_model_version=args.mode_of_death_model_version,
        filters={
            "cv_model_used__version": args.cv_model_version,
            "id__in": ids_for_chunk,
        },
        results_path=args.path_to_mod_results_csv,
    )
    ylm.db.models.db.close_old_connections()

    update_t_offsets.update_with_timestamps(args.experiment_name)
    print("Updated acquisition times from timestamps")

    mark_experiment_as_processed(args.experiment_name)


if __name__ == "__main__":
    ylm.db.connect()
    main()
