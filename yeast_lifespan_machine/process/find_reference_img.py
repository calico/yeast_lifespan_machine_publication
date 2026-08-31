import argparse
import json
import numpy as np

import logging

from yeast_lifespan_machine.process._logging import configure_logging

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import stack_utils
from yeast_lifespan_machine.utils.image_store import POSITIONS_PER_CHANNEL

from yeast_lifespan_machine.process import image_access
from yeast_lifespan_machine.process.utils import get_function_args

VERBOSE = False

configure_logging()
logger = logging.getLogger(__name__)


def find_reference_img(
    experiment_name, pos_idx, im_idx=0, t_idx=20, z_idx=None, **kwargs
):
    """Find the reference image for a given set of indexes."""
    if z_idx is None:
        z_idx = slice(None, None, None)
    assert isinstance(z_idx, slice) | isinstance(
        z_idx, int
    ), "z_idx must be a slice or an integer"
    assert isinstance(im_idx, int), "im_idx must be an integer"
    assert isinstance(pos_idx, int), "pos_idx must be an integer"
    assert isinstance(t_idx, slice) | isinstance(
        t_idx, int
    ), "t_idx must be a slice or an integer"

    logger.info("Inputs are valid")
    args = locals().copy()
    args.pop("kwargs", None)
    args.pop("z_idx")  ## remove this from the args
    args.pop("t_idx")  ## remove this from the args
    store = image_access.open_store(experiment_name, **kwargs)

    logger.info("Got image store")

    if isinstance(z_idx, int):
        z_idx = slice(z_idx, z_idx + 1, None)
    if isinstance(t_idx, int):
        t_idx = slice(t_idx, t_idx + 1, None)
    m, p = divmod(pos_idx, POSITIONS_PER_CHANNEL)
    tzyx = store[m, p, t_idx, z_idx, im_idx]
    reshaped_img = tzyx.reshape(-1, *tzyx.shape[-2:])
    focus_idx = stack_utils.find_best_focus(reshaped_img[:, 512:-512, 512:-512])
    focus_t_idx, focus_z_idx = np.unravel_index(focus_idx, tzyx.shape[:2])
    t_start = 0 if t_idx.start is None else t_idx.start
    z_start = 0 if z_idx.start is None else z_idx.start
    data_dict = {
        "pos_idx": pos_idx,
        "t_idx": int(t_start + focus_t_idx),
        "z_idx": int(z_start + focus_z_idx),
        "im_idx": im_idx,
    }
    data_dict.update(args)
    return data_dict


def test():
    args = {
        "experiment_name": "20240229_BYxDHY",
        "pos_idx": 0,
        "t_idx": 20,
        "z_idx": None,
        "im_idx": 0,
    }
    data_dict = find_reference_img(**args)
    s = json.dumps(data_dict, indent=2)
    logger.info(s)


def main(json_output=None, **kwargs):
    ## check that all of the arguments are present
    data_dict = find_reference_img(**kwargs)
    s = json.dumps(data_dict, indent=2)
    if json_output is not None:
        with open(json_output, "w") as f:
            f.write(s)
    else:
        logger.info(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test", action="store_true", help="Run tests (ignores filenames)"
    )
    parser.add_argument(
        "--json_input", "-i", type=str, help="JSON input file", default=None
    )
    parser.add_argument(
        "--json_output", "-o", type=str, help="JSON output file", default=None
    )

    parser.add_argument(
        "--experiment_name", "-e", type=str, help="Name of the experiment", default=None
    )
    parser.add_argument(
        "--pos_idx", "-p", type=int, help="Position index", default=None
    )
    parser.add_argument("--t_idx", "-t", type=int, help="Time index", default=20)
    parser.add_argument("--im_idx", "-c", type=int, help="Image index", default=0)
    parser.add_argument(
        "--z_idx", "-z", type=int, help="Optional Z index", default=None
    )

    cl_args = parser.parse_args()
    cl_args = vars(cl_args)  # Turn this into a dictionary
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
    args.update({k: v for k, v in cl_args.items() if v is not None})
    ## Check for any missing arguments
    reqs, opts = get_function_args(find_reference_img)
    assert all(
        [k in args for k in reqs]
    ), f"Missing arguments: {set(reqs)-set(args.keys())}"
    ## Remove any arguments that are not needed
    args = {k: v for k, v in args.items() if k in reqs + opts}
    ylm.db.connect()
    main(json_output=json_output, **args)
