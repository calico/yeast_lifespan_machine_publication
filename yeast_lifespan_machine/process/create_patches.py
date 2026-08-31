import argparse
import os
import json

# Use YLM's vendored tifffile (a pinned copy of tifffile 2020.7.4) instead
# of the pip-installed package. See find_catchers.py for the rationale.
from yeast_lifespan_machine.utils import tifffile

import logging

from yeast_lifespan_machine.process._logging import configure_logging

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import stack_registration
from yeast_lifespan_machine.utils.image_store import POSITIONS_PER_CHANNEL
from yeast_lifespan_machine.process import image_access
from yeast_lifespan_machine.process.utils import get_function_args, expand_json

configure_logging()
logger = logging.getLogger(__name__)

VERBOSE = False


def create_catcher_patches(
    experiment_name,
    catcher_locs,
    pos_idx,
    t_idx,
    z_idx=None,
    im_idx=None,
    catcher_patch_size=256,
    drift_y=0,
    drift_x=0,
    version=None,
    tif_dir=None,
    **kwargs,
):
    """Create catcher patches."""
    ## Check index inputs
    assert isinstance(pos_idx, int), "pos_idx must be an integer"
    assert isinstance(t_idx, int), "t_idx must be an integer"
    if z_idx is None:
        z_idx = slice(None, None, None)
    elif isinstance(z_idx, int):
        z_idx = slice(z_idx, z_idx + 1, None)
    assert isinstance(z_idx, slice), "z_idx must be a slice or an integer"
    if im_idx is None:
        im_idx = slice(None, None, None)
    elif isinstance(im_idx, int):
        im_idx = slice(im_idx, im_idx + 1, None)
    assert isinstance(im_idx, slice), "im_idx must be a slice or an integer"
    args = locals().copy()
    args.pop("z_idx")  ## remove this from the args, it gets added back in later
    args.pop("im_idx")  ## remove this from the args, it gets added back in later
    args.pop("kwargs", None)

    ## Load images
    store = image_access.open_store(experiment_name, **kwargs)
    _, num_z, num_c, _ = store.img_to_bool.shape
    args["z_idxs"] = list(range(num_z))[z_idx]
    args["im_idxs"] = list(range(num_c))[im_idx]
    m, p = divmod(pos_idx, POSITIONS_PER_CHANNEL)
    czyx = store[m, p, t_idx, z_idx, im_idx]
    original_shape = czyx.shape
    ## Correct for drift
    czyx = czyx.reshape(-1, *czyx.shape[-2:])
    apply_registration_shifts_options = {}  # placeholder
    drift = [drift_y, drift_x]
    try:
        stack_registration.apply_registration_shifts(
            czyx,
            registration_shifts=[drift for i in range(len(czyx))],
            **apply_registration_shifts_options,
        )
    except ValueError:
        ## Sometimes the drift calculation return NaNs
        ## We can just skip the drift correction in this case
        logger.warning(
            f"Could not apply drift correction {experiment_name}p{pos_idx}t{t_idx}"
        )
        logger.warning(f"   Drift: {drift}")
    czyx[czyx >= 2**16] = 2**16 - 1  ## clip to 16-bit
    czyx = czyx.reshape(original_shape).astype("uint16")
    ## Create catcher patches
    catcher_patches = []
    h = w = catcher_patch_size
    for i, c in enumerate(catcher_locs):
        x, y = c["x"], c["y"]
        catcher_patches.append(
            czyx[:, :, y - h // 2 : y + h // 2, x - w // 2 : x + w // 2]
        )
    ## Create catcher names
    _name = f"{experiment_name}"
    if version is not None:
        _name += f"_v{version}"
    _name += f"_Pos{pos_idx:03d}"
    catcher_names = [
        _name + f"_x{c.get('x_rel', c['x']):04d}_y{c.get('y_rel', c['y']):04d}"
        for c in catcher_locs
    ]

    ## Create paths to save tiffs
    z_ = f"z{'-'.join([str(z) for z in args.get('z_idxs')])}"
    c_ = f"c{'-'.join([str(c) for c in args.get('im_idxs')])}"
    if tif_dir is not None:
        paths = [
            os.path.join(tif_dir, f"{n}_{z_}_{c_}_t{t_idx:04d}.tif")
            for n in catcher_names
        ]
        os.makedirs(tif_dir, exist_ok=True)
        for p, catcher_patch in zip(paths, catcher_patches):
            tifffile.imsave(p, catcher_patch)
    else:
        paths = [None for n in catcher_names]
    ## Create dicionary of catcher patch information
    catcher_patch_info = [
        {"name": n, "path": p, **c}
        for n, p, c in zip(catcher_names, paths, catcher_locs)
    ]
    data_dict = {"catcher_patches": catcher_patch_info}
    data_dict.update(args)
    return data_dict


def test():
    args = {
        "experiment_name": "20240229_BYxDHY",
        "pos_idx": 0,
        "t_idx": 20,
        "drift_y": 5.0,
        "drift_x": 5.3,
        "catcher_locs": [
            {"y": 1188, "x": 1334, "y_rel": 1188, "x_rel": 1334},
        ],
        "output_dir": "/path/to/ylm_catcher_patches_test",
    }
    data_dict = create_catcher_patches(**args)
    s = json.dumps(data_dict, indent=2)
    logger.info(s)


def main(json_output=None, **kwargs):
    ## check that all of the arguments are present
    data_dict = create_catcher_patches(**kwargs)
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
        "--catcher_locs", type=str, help="JSON string/file", default=None
    )
    parser.add_argument("--drifts", type=str, help="JSON string/file", default=None)

    parser.add_argument(
        "--experiment_name", "-e", type=str, help="Name of the experiment", default=None
    )
    parser.add_argument(
        "--pos_idx", "-p", type=int, help="Position index", default=None
    )
    parser.add_argument("--t_idx", "-t", type=int, help="Time index", default=None)

    parser.add_argument("--z_idx", "-z", type=int, help="Z index", default=None)
    parser.add_argument("--im_idx", "-c", type=int, help="Image index", default=None)

    parser.add_argument(
        "--im_start", type=int, help="First image to process", default=None
    )
    parser.add_argument(
        "--im_end", type=int, help="Last image to process", default=None
    )
    parser.add_argument("--im_step", type=int, help="Image step", default=None)

    parser.add_argument(
        "--z_start", type=int, help="First z index to process", default=None
    )
    parser.add_argument(
        "--z_end", type=int, help="Last z index to process", default=None
    )
    parser.add_argument("--z_step", type=int, help="Z index step", default=None)

    parser.add_argument("--drift_y", type=float, help="Drift in y", default=0)
    parser.add_argument("--drift_x", type=float, help="Drift in x", default=0)

    parser.add_argument("--tif_dir", type=str, help="Output directory", default=None)
    parser.add_argument(
        "--version", type=str, help="Version of the catcher patches", default=None
    )
    parser.add_argument("--catcher_patch_size", type=int, default=256)

    cl_args = parser.parse_args()
    cl_args = vars(cl_args)  # Turn this into a dictionary
    ## remove the variables that change behavior
    json_input = cl_args.pop("json_input")
    json_output = cl_args.pop("json_output")
    testing = cl_args.pop("test")

    if testing:
        ylm.db.connect()
        test()
        exit()
    elif json_input is not None:
        with open(json_input, "r") as f:
            args = json.load(f)
    else:
        args = {}
    # Update catcher_locs/drifts arguments if None
    if cl_args["catcher_locs"] is not None:
        args["catcher_locs"] = cl_args["catcher_locs"]
    if "catcher_locs" in args:
        args["catcher_locs"] = expand_json(args["catcher_locs"])
        if "catcher_locs" in args["catcher_locs"]:
            args["catcher_locs_json"] = args["catcher_locs"].copy()
            args["catcher_locs"] = args["catcher_locs"]["catcher_locs"]
    if "drifts" in args:
        args["drifts"] = expand_json(args["drifts"])
        for k in ["drift_y", "drift_x"]:
            if k in args["drifts"]:
                args[k] = args["drifts"][k]
    if cl_args["drifts"] is not None:
        cl_args["drifts"] = expand_json(cl_args["drifts"])
        for k in ["drift_y", "drift_x"]:
            if k in cl_args["drifts"]:
                args[k] = cl_args["drifts"][k]
    ## Update the arguments with any CL arguments that are not None
    args.update(
        {
            k: v
            for k, v in cl_args.items()
            if v is not None and k not in ["catcher_locs", "drifts"]
        }
    )
    ## Use start/end/step arguments to create slices if provided
    for d in ["z", "im"]:
        if any([f"{d}_{s}" in args for s in ["start", "end", "step"]]):
            assert (
                f"{d}_idx" not in args
            ), "Cannot provide both {d}_idx and {d}_start/end/step"
            args[f"{d}_idx"] = slice(
                args.get(f"{d}_start", None),
                args.get(f"{d}_end", None),
                args.get(f"{d}_step", None),
            )
    ## Check for any missing arguments
    reqs, opts = get_function_args(create_catcher_patches)
    assert all(
        [k in args for k in reqs]
    ), f"Missing arguments: {set(reqs)-set(args.keys())}"
    ## Remove any arguments that are not needed
    args = {k: v for k, v in args.items() if k in reqs + opts}

    main(json_output=json_output, **args)
