import argparse
import os
import json
import glob


import logging

from yeast_lifespan_machine.process._logging import configure_logging

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.process import image_access
from yeast_lifespan_machine.process.utils import get_function_args, expand_json

configure_logging()
logger = logging.getLogger(__name__)


def curate_data(
    experiment_name, pos_idx, catcher_locs=None, ref_idxs=None, t_idx=None, **kwargs
):
    store = image_access.open_store(experiment_name, **kwargs)
    num_p, num_z, num_c, num_t = store.img_to_bool.shape

    ## If not provided, load the reference and catcher locations from JSONs
    if ref_idxs is None:
        ref_json = os.path.join(f"{experiment_name}.{pos_idx}.reference.json")
        with open(ref_json, "r") as f:
            ref_idxs = json.loads(f.read())
    if catcher_locs is None:
        catcher_json = os.path.join(f"{experiment_name}.{pos_idx}.catcher.json")
        with open(catcher_json, "r") as f:
            catcher_locs = json.loads(f.read())
    ## Load all the drift files
    drift_jsons = glob.glob(f"{experiment_name}.{pos_idx}.*.drift.json")
    drift_jsons.sort(key=lambda x: int(x.split(".")[-3]))
    _t = list(range(num_t))[t_idx]
    assert len(drift_jsons) == len(_t), (
        "Number of drift files does not match number of timepoints expected.\n"
        f"Expected: {len(_t)}, Found: {len(drift_jsons)}"
    )
    drifts = []
    for t, drift_json in zip(_t, drift_jsons):
        with open(drift_json, "r") as f:
            drifts.append(json.loads(f.read()))

    drifts = [[round(d["drift_y"], 1), round(d["drift_x"], 1)] for d in drifts]
    ref_t_idx = ref_idxs["t_idx"]
    ref_z_idx = ref_idxs["z_idx"]
    catcher_locs = (
        catcher_locs["catcher_locs"] if "catcher_locs" in catcher_locs else catcher_locs
    )

    data_dict = {
        "drifts_yx": drifts,
        "ref_t_idx": ref_t_idx,
        "ref_z_idx": ref_z_idx,
        "catcher_locs": catcher_locs,
        "experiment_name": experiment_name,
        "pos_idx": pos_idx,
    }
    return data_dict


def test():
    args = {
        "experiment_name": "20240229_BYxDHY",
        "pos_idx": 0,
    }
    data_dict = curate_data(**args)
    s = json.dumps(data_dict, indent=2)
    logger.info(s)


def main(json_output=None, **kwargs):
    ## check that all of the arguments are present
    data_dict = curate_data(**kwargs)
    s = json.dumps(data_dict, indent=2)
    if json_output is not None:
        with open(json_output, "w") as f:
            f.write(s)
    else:
        logger.info(s)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_name", type=str)
    parser.add_argument("pos_idx", type=int)

    parser.add_argument(
        "--catcher_locs", "-c", type=str, help="JSON string/file", default=None
    )
    parser.add_argument(
        "--ref_idxs",
        "-ref",
        type=str,
        help="Reference position index json string",
        default=None,
    )

    parser.add_argument("--t_start", type=int, default=None)
    parser.add_argument("--t_end", type=int, default=None)
    parser.add_argument("--t_step", type=int, default=None)

    parser.add_argument(
        "--json_input", "-i", type=str, help="JSON input file", default=None
    )
    parser.add_argument(
        "--json_output", "-o", type=str, help="JSON output file", default=None
    )
    parser.add_argument(
        "--test", action="store_true", help="Run tests (ignores filenames)"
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
    ## Update the arguments with any CL arguments that are not None
    if cl_args["catcher_locs"] is not None:
        args["catcher_locs"] = cl_args["catcher_locs"]
    if "catcher_locs" in args:
        args["catcher_locs"] = expand_json(args["catcher_locs"])
        if "catcher_locs" in args["catcher_locs"]:
            args["catcher_locs_json"] = args["catcher_locs"].copy()
            args["catcher_locs"] = args["catcher_locs"]["catcher_locs"]

    idx_args = ["t_start", "t_end", "t_step"]
    for k in idx_args:
        if cl_args[k] is not None:
            args[k] = cl_args[k]
        elif k in args:
            pass
        else:
            args[k] = None
    args.update(
        {
            k: v
            for k, v in cl_args.items()
            if v is not None and k not in ["catcher_locs"] + idx_args
        }
    )
    ## Parse ref_idxs (if nessesary)
    args["ref_idxs"] = expand_json(args["ref_idxs"])
    ## Create a slice object for t_idx
    args["t_idx"] = slice(args.pop("t_start"), args.pop("t_end"), args.pop("t_step"))
    ## Check for any missing arguments
    reqs, opts = get_function_args(curate_data)
    assert all(
        [k in args for k in reqs]
    ), f"Missing arguments: {set(reqs)-set(args.keys())}"
    ## Remove any arguments that are not needed
    args = {k: v for k, v in args.items() if k in reqs + opts}
    ylm.db.connect()
    main(json_output=json_output, **args)
