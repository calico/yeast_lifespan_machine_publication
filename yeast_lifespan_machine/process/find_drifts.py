import argparse
import json
import numpy as np

import logging

from yeast_lifespan_machine.process._logging import configure_logging

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import stack_utils
from yeast_lifespan_machine.utils import stack_registration
from yeast_lifespan_machine.utils.image_store import POSITIONS_PER_CHANNEL
from yeast_lifespan_machine.process import image_access
from yeast_lifespan_machine.process.utils import get_function_args, expand_json

VERBOSE = False

configure_logging()
logger = logging.getLogger(__name__)


def calculate_drifts_from_reference(
    experiment_name,
    ref_idxs,
    pos_idx,
    t_idx,
    im_idx,
    z_idx=None,
    max_shift=64,
    crop_pix=256,
    **kwargs,
):
    """Calculate drifts from a reference image."""
    ## Check reference input
    assert isinstance(ref_idxs, dict), "ref_idxs must be a dictionary"
    assert all([k in ref_idxs for k in ["pos_idx", "t_idx", "z_idx", "im_idx"]])
    ## Check index inputs
    if z_idx is None:
        z_idx = slice(None, None, None)
    elif isinstance(z_idx, int):
        z_idx = slice(z_idx, z_idx + 1, None)
    assert isinstance(pos_idx, int), "pos_idx must be an integer"
    assert isinstance(t_idx, int), "t_idx must be an integer"
    assert isinstance(z_idx, slice), "z_idx must be a slice or an integer"
    assert isinstance(im_idx, int), "im_idx must be an integer"
    args = locals().copy()
    args.pop("z_idx")  ## remove this from the args, it gets added back in later
    args.pop("kwargs", None)
    store = image_access.open_store(experiment_name, **kwargs)
    m, p_ = divmod(pos_idx, POSITIONS_PER_CHANNEL)
    zyx = store[m, p_, t_idx, z_idx, im_idx]
    z_idx = stack_utils.find_best_focus(
        zyx[:, 512:-512, 512:-512]
    )  # after this z_idx will be an integer
    p, t, z, c = [ref_idxs[k] for k in ["pos_idx", "t_idx", "z_idx", "im_idx"]]
    ref_m, ref_p = divmod(p, POSITIONS_PER_CHANNEL)
    ref_yx = store[ref_m, ref_p, t, z, c]
    best_focus_zyx = zyx[z_idx : z_idx + 1, :, :]
    cropped_slice_to_align = best_focus_zyx[
        :, crop_pix:-crop_pix, crop_pix:-crop_pix
    ].astype("float32")
    align_to_this_slice = ref_yx[crop_pix:-crop_pix, crop_pix:-crop_pix].astype(
        "float32"
    )

    patch_size = align_to_this_slice.shape[-1]
    stack_registration_options = {
        "fourier_cutoff_radius": 0.1,
        "shift_mask": np.fft.fftshift(
            np.pad(
                np.ones((max_shift * 2, max_shift * 2)),
                (patch_size - max_shift * 2) // 2,
                mode="constant",
                constant_values=0,
            ).astype("float32")
        ),
    }
    drift = stack_registration.stack_registration(
        cropped_slice_to_align,
        align_to_this_slice=align_to_this_slice,
        register_in_place=False,
        **stack_registration_options,
    ).squeeze()
    data_dict = {
        "z_idx": int(z_idx),  # could be a np.int64
        "drift_y": drift.tolist()[0],
        "drift_x": drift.tolist()[1],
    }
    data_dict.update(args)
    return data_dict


def test():
    args = {
        "experiment_name": "20240229_BYxDHY",
        "pos_idx": 0,
        "t_idx": 20,
        "z_idx": 1,
        "im_idx": 0,
        "ref_idxs": {
            "pos_idx": 0,
            "t_idx": 20,
            "z_idx": 1,
            "im_idx": 0,
        },
    }
    data_dict = calculate_drifts_from_reference(**args)
    s = json.dumps(data_dict, indent=2)
    logger.info(s)


def main(json_output=None, **kwargs):
    ## check that all of the arguments are present
    data_dict = calculate_drifts_from_reference(**kwargs)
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
    parser.add_argument("--t_idx", "-t", type=int, help="Time index", default=None)
    parser.add_argument("--im_idx", "-c", type=int, help="Image index", default=None)
    parser.add_argument(
        "--z_idx", "-z", type=int, help="Optional Z index", default=None
    )
    parser.add_argument(
        "--ref_idxs",
        "-ref",
        type=str,
        help="Reference position index json string",
        default=None,
    )

    parser.add_argument(
        "--max_shift", type=int, help="Maximum shift allowed", default=None
    )
    parser.add_argument(
        "--crop_pix", type=int, help="Number of pixels to crop", default=None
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
    reqs, opts = get_function_args(calculate_drifts_from_reference)
    assert all(
        [k in args for k in reqs]
    ), f"Missing arguments: {set(reqs)-set(args.keys())}"
    ## Parse ref_idxs (if nessesary)
    args["ref_idxs"] = expand_json(args["ref_idxs"])
    ## Remove any arguments that are not needed
    args = {k: v for k, v in args.items() if k in reqs + opts}
    main(json_output=json_output, **args)
