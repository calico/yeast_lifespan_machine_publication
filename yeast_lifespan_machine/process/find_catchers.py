import argparse
import os
import json

import numpy as np

import logging

from yeast_lifespan_machine.process._logging import configure_logging

import yeast_lifespan_machine as ylm

# Use YLM's vendored tifffile (a pinned copy of tifffile 2020.7.4) instead
# of the pip-installed package. YLM made this vendoring decision so the
# whole tetrad ecosystem stays on a known-good tifffile API; using their
# module avoids the breakage from upstream tifffile's 2024 removal of
# the `imsave` alias and `compress=` keyword.
from yeast_lifespan_machine.utils import tifffile
from yeast_lifespan_machine.utils.image_store import POSITIONS_PER_CHANNEL
from yeast_lifespan_machine.analysis.processor_pipeline.utilities import (
    iterative_catcher_finder,
)
from yeast_lifespan_machine.process import image_access
from yeast_lifespan_machine.process.utils import get_function_args

VERBOSE = False

configure_logging()
logger = logging.getLogger(__name__)


def load_template(template_to_use):
    """Load a template image."""
    if isinstance(template_to_use, np.ndarray):
        pass  ## image was pass
    elif isinstance(template_to_use, str):
        if os.path.exists(template_to_use):
            template_to_use = tifffile.imread(template_to_use)
        elif template_to_use == "BF":
            template_to_use = tifffile.imread(
                os.path.join(
                    os.path.dirname(__file__),
                    "resources/catcher_template_detectdiv.tif",
                )
            )
        elif template_to_use == "DIC":
            template_to_use = tifffile.imread(
                os.path.join(
                    os.path.dirname(__file__),
                    "resources/catcher_template_dic.tif",
                )
            )
        else:
            raise ValueError(
                "Unable to load catcher template. `template_to_use` must "
                'either be "BF", "DIC", a path to a tif, or a 2d-array. '
                f" Not: `{template_to_use}`"
            )
    return template_to_use


def remove_illegal_catchers(
    catcher_locs, img_shape=(2048, 2048), catcher_patch_size=256
):
    """Will remove catchers that are too close to the edge of images to
    be able to crop a patch of the appropriate size.
    """
    catcher_locs = catcher_locs
    legal_catcher_locs = []
    for i, (y, x) in enumerate(catcher_locs):
        x, y = round(float(x)), round(float(y))
        h = w = catcher_patch_size
        conditions = (
            ((y - h // 2) < 0),
            ((y + h // 2) > img_shape[-2]),
            ((x - w // 2) < 0),
            ((x + w // 2) > img_shape[-1]),
        )
        if not any(conditions):
            legal_catcher_locs.append([y, x])
    catcher_locs = np.asarray(legal_catcher_locs)
    return catcher_locs


def get_absolute_catcher_coords(y=0, x=0, shape=(2048, 2048), rotation=0):
    """Get the x,y coordinates in image that has been de-rotated.

    This method is probably expensive, but I dont want to screw up the
    logic.
    """
    if rotation % 90 != 0:
        raise ValueError("Rotation must be a multiple of 90 degrees.")
    if rotation % 360 == 0:
        return y, x
    a = np.zeros(shape, dtype=bool)
    a[y, x] = 1
    a = np.rot90(a, -1 * rotation // 90, axes=(-2, -1))
    return np.unravel_index(a.argmax(), a.shape)


def find_catchers(
    experiment_name,
    pos_idx,
    t_idx,
    z_idx,
    im_idx,
    template_to_use="BF",
    num_iterations=3,
    experiment_shape=None,
    channel_names=None,
    img_to_bool=None,
    camera_rotation=None,
    bucket=None,
    raw_dir=None,
    **kwargs,
):
    """Find the catcher images for a given set of indexes."""
    assert isinstance(z_idx, int), "z_idx must be an integer"
    assert isinstance(im_idx, int), "im_idx must be an integer"
    assert isinstance(pos_idx, int), "pos_idx must be an integer"
    assert isinstance(t_idx, int), "t_idx must be an integer"
    args = dict(locals())  ## get copy of all the arguments
    args.pop("kwargs")  ## remove kwargs from the dictionary
    args.pop("experiment_shape")  ## remove this from the args
    args.pop("channel_names")  ## remove this from the args
    args.pop("img_to_bool")  ## remove this from the args
    args.pop("camera_rotation")  ## remove this from the args
    args.pop("raw_dir")  ## remove this from the args
    store = image_access.open_store(
        experiment_name,
        experiment_shape=experiment_shape,
        channel_names=channel_names,
        img_to_bool=img_to_bool,
        camera_rotation=camera_rotation,
        raw_dir=raw_dir,
    )
    if camera_rotation is None:
        camera_rotation = store.metadata["camera_rotation"]
    m, p = divmod(pos_idx, POSITIONS_PER_CHANNEL)
    yx = store[m, p, t_idx, z_idx, im_idx]

    template_to_use = load_template(template_to_use)
    template_to_use = np.rot90(
        template_to_use,
        k=(-1 * camera_rotation // 90),
        axes=(-2, -1),
    )

    possible_locs = iterative_catcher_finder(
        yx, template_to_use, num_iterations, **kwargs
    )
    catcher_locs_yx = remove_illegal_catchers(possible_locs, yx.shape)
    catcher_locs_yx_abs = [
        get_absolute_catcher_coords(
            y=y, x=x, shape=yx.shape, rotation=camera_rotation
        )
        for y, x in catcher_locs_yx
    ]

    catcher_locs_dicts = [
        {
            "y": y,
            "x": x,
            "y_rel": int(y_rel),
            "x_rel": int(x_rel),
        }
        for (y, x), (y_rel, x_rel) in zip(catcher_locs_yx.tolist(), catcher_locs_yx_abs)
    ]
    data_dict = {**args, "catcher_locs": catcher_locs_dicts}
    return data_dict


def main(json_output=None, **kwargs):
    ## check that all of the arguments are present
    assert all(
        [
            k in kwargs
            for k in ["experiment_name", "pos_idx", "im_idx", "t_idx", "z_idx"]
        ]
    )
    data_dict = find_catchers(**kwargs)
    s = json.dumps(data_dict, indent=2)
    if json_output is not None:
        with open(json_output, "w") as f:
            f.write(s)
    else:
        logger.info(s)


def test():
    args = {
        "experiment_name": "20240229_BYxDHY",
        "pos_idx": 0,
        "t_idx": 20,
        "z_idx": 1,
        "im_idx": 0,
    }
    data_dict = find_catchers(**args)
    s = json.dumps(data_dict, indent=2)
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
    parser.add_argument("--z_idx", "-z", type=int, help="Z index", default=None)

    parser.add_argument(
        "--template_to_use", type=str, help="Template to use", default="BF"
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
    reqs, opts = get_function_args(find_catchers)
    assert all(
        [k in args for k in reqs]
    ), f"Missing arguments: {set(reqs)-set(args.keys())}"
    ## Remove any arguments that are not needed
    args = {k: v for k, v in args.items() if k in reqs + opts}
    ylm.db.connect()
    main(json_output=json_output, **args)
