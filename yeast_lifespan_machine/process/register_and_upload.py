import argparse
import json
import datetime
import logging

from yeast_lifespan_machine.process._logging import configure_logging


import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.process.db_retry import retry_on_db_contention
from yeast_lifespan_machine.process.utils import expand_json

## Constants
POSITIONS_PER_CHANNEL = 9
VERSION = "gcs0.1.0"

configure_logging()
logger = logging.getLogger(__name__)


@retry_on_db_contention
def register_processing_data(curated_processing_data, version):
    """Idempotent registration of a position's processing data.

    Wrapped with retry_on_db_contention for exponential backoff and retry in the case of database contention errors.
    """
    assert (
        "pos_idx" in curated_processing_data
    ), "pos_idx must be in the curated_processing_data"
    cpd, c = ylm.db.models.CatcherProcessingData.objects.get_or_create(
        version=version, position=curated_processing_data.get("pos_idx")
    )
    cpd.data = json.dumps(curated_processing_data)
    cpd.save()
    curated_processing_data["data_id"] = cpd.id
    return cpd


@retry_on_db_contention
def register_stack_with_sql_database(stack_info, version=None, data=None):
    """Register a stack with SQL.

    Wrapped with retry_on_db_contention for exponential backoff and retry in the case of database contention errors.
    """

    e = ylm.db.models.ExperimentConfig.objects.get(name=stack_info["experiment"])
    c = ylm.db.models.ChannelLayout.objects.get(
        device_layout__experiment=e,
        channel_number=stack_info["pos_idx"] // POSITIONS_PER_CHANNEL + 1,
    )
    if version is None and "version_id" in stack_info:
        try:
            version = ylm.db.models.CatcherProcessingVersion.objects.get(
                id=stack_info["version_id"]
            )
        except ylm.db.models.CatcherProcessingVersion.DoesNotExist:
            version = None
    if data is None and "data_id" in stack_info:
        try:
            data = ylm.db.models.CatcherProcessingData.objects.get(
                id=stack_info["data_id"]
            )
        except ylm.db.models.CatcherProcessingData.DoesNotExist:
            data = None

    catcher, created = ylm.db.models.ProcessedCatcher.objects.get_or_create(
        name=stack_info["name"],
        experiment=e,
        channel=c,
        version=VERSION,
        position_number=stack_info["pos_idx"],
    )
    catcher.processed_jpg = stack_info.get("jpg_path", None)
    catcher.processed_tif = stack_info.get("tif_path", None)
    if version is not None:
        catcher.processor_version = version
    if data is not None:
        catcher.processor_data = data
    catcher.date_created = datetime.datetime.today()
    catcher.save()
    stack_info["catcher_db_id"] = catcher.id
    return stack_info


@retry_on_db_contention
def update_stack_in_sql_database(stack_info):
    """Update an existing stack in the SQL database.

    Wrapped with retry_on_db_contention for exponential backoff and retry in the case of database contention errors.
    """
    if "catcher_db_id" not in stack_info:
        raise ValueError("Stack info must contain 'catcher_db_id' to update.")
    catcher = ylm.db.models.ProcessedCatcher.objects.get(id=stack_info["catcher_db_id"])
    jpg_path = stack_info.get("jpg_path", None)
    tif_path = stack_info.get("tif_path", None)
    if jpg_path is not None:
        catcher.processed_jpg = jpg_path
    if tif_path is not None:
        catcher.processed_tif = tif_path
    catcher.date_created = datetime.datetime.today()
    catcher.save()
    return stack_info


def main(json_output=None, **kwargs):
    assembled_stacks_info = kwargs["assembled_stacks_info"]
    ## Register the processing data
    if kwargs.get("version_id", None) is not None:
        v = ylm.db.models.CatcherProcessingVersion.objects.get(id=kwargs["version_id"])
        cpd = register_processing_data(kwargs["curated_processing_data"], v)
    else:
        v = None
        cpd = None
    ## Register the stacks with the SQL database
    registered_info = []
    for stack_info in assembled_stacks_info:
        stack_info.update()
        info = register_stack_with_sql_database(stack_info, version=v, data=cpd)
        registered_info.append(info)
    s = json.dumps(registered_info, indent=2)
    if json_output is not None:
        with open(json_output, "w") as f:
            f.write(s)
    else:
        logger.info(s)


def test():
    raise NotImplementedError("No test implemented")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json_input", "-i", type=str, help="JSON input file", default=None
    )
    parser.add_argument(
        "--json_output", "-o", type=str, help="JSON output file", default=None
    )
    parser.add_argument(
        "--test", action="store_true", help="Run tests (ignores filenames)"
    )

    parser.add_argument(
        "--assembled_stacks_info", type=str, help="JSON input file", default=None
    )
    parser.add_argument(
        "--tif_dir", type=str, help="Directory containing the tif files", default=None
    )

    parser.add_argument("--version_id", type=int, help="Version ID", default=None)
    parser.add_argument(
        "--curated_processing_data",
        type=str,
        help="Curated processing data",
        default=None,
    )
    parser.add_argument(
        "--num_workers", type=int, default=8, help="Number of workers to use"
    )
    cl_args = parser.parse_args()
    cl_args = vars(cl_args)

    ## remove the variables that change behavior
    json_input = cl_args.pop("json_input")
    json_output = cl_args.pop("json_output")
    testing = cl_args.pop("test")

    if testing:  # ignore everything else
        ylm.db.connect()
        test()
        exit()
    elif json_input is not None:
        with open(json_input, "r") as f:
            args = json.load(f)
    else:
        args = {}

    args.update({k: v for k, v in cl_args.items() if v is not None})
    args["assembled_stacks_info"] = expand_json(args["assembled_stacks_info"])
    args["curated_processing_data"] = expand_json(args["curated_processing_data"])

    ylm.db.connect()
    main(json_output=json_output, **args)
