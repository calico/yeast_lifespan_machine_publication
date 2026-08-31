import argparse
import os
import time

import logging

from yeast_lifespan_machine.process._logging import configure_logging


import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import config
from yeast_lifespan_machine.process import image_access
from yeast_lifespan_machine.process.utils import quiet_conntect, get_function_args

configure_logging()
logger = logging.getLogger(__name__)


def wait_on_images(
    experiment_name,
    pos_idx=None,
    im_idx=None,
    t_idx=None,
    z_idx=None,
    img_to_bool=None,
    channel_names=None,
    raw_dir=None,
    poll_freq_seconds=60,
    time_to_wait_seconds=300,
):
    """Poll the local raw-images directory until the expected images appear.

    The public release reads raw images from local disk only (no cloud
    storage), so this waits on files under ``raw_dir`` (defaults to the
    ``RAW_IMAGES_DIR`` config value). ``img_to_bool`` / ``channel_names`` are
    fetched from the experiment config if not supplied.
    """
    if z_idx is None:
        z_idx = slice(None, None, None)
    assert isinstance(z_idx, slice) | isinstance(
        z_idx, int
    ), "z_idx must be a slice or an integer"
    if isinstance(z_idx, int):
        z_idx = slice(z_idx, z_idx + 1, None)

    if pos_idx is None:
        pos_idx = slice(None, None, None)
    assert isinstance(pos_idx, slice) | isinstance(
        pos_idx, int
    ), "pos_idx must be a slice or an integer"
    if isinstance(pos_idx, int):
        pos_idx = slice(pos_idx, pos_idx + 1, None)

    if t_idx is None:
        t_idx = slice(None, None, None)
    assert isinstance(t_idx, slice) | isinstance(
        t_idx, int
    ), "t_idx must be a slice or an integer"
    if isinstance(t_idx, int):
        t_idx = slice(t_idx, t_idx + 1, None)

    if im_idx is None:
        im_idx = slice(None, None, None)
    assert isinstance(im_idx, slice) | isinstance(
        im_idx, int
    ), "im_idx must be a slice or an integer"
    if isinstance(im_idx, int):
        im_idx = slice(im_idx, im_idx + 1, None)

    if img_to_bool is None or channel_names is None:
        ec = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
        if img_to_bool is None:
            img_to_bool = ec.get_img_to_bool()
        if channel_names is None:
            channel_names = ec.get_img_names()

    if raw_dir is None:
        raw_dir = config.CONFIG.get("RAW_IMAGES_DIR")

    # img_to_bool is (P, Z, C, T)
    num_expected = img_to_bool[pos_idx, z_idx, im_idx, t_idx].sum()
    paths_to_check = image_access.local_paths_for(
        experiment_name,
        raw_dir,
        pos_idx,
        t_idx,
        z_idx,
        im_idx,
        channel_names=channel_names,
        img_to_bool=img_to_bool,
    )
    waited = 0
    while True:
        num_found = sum(
            [os.path.exists(p) for p in paths_to_check.ravel() if p is not None]
        )
        if num_found < num_expected:
            logger.info(
                f"{num_found} of {num_expected} images found. "
                "Waiting for images to become available."
            )
            if waited >= time_to_wait_seconds:
                logger.error(
                    f"Waited {waited} seconds for images, but only found "
                    f"{num_found} of {num_expected}. Giving up."
                )
                raise TimeoutError(
                    "Timed out waiting for images to become available."
                )
            time.sleep(poll_freq_seconds)
            waited += poll_freq_seconds
        else:
            logger.info(f"Found all {num_expected} images locally.")
            return


def get_im_type(im_idx, experiment_name):
    experiment_config_obj = ylm.db.models.ExperimentConfig.objects.get(
        name=experiment_name
    )
    c = experiment_config_obj.experimentimagingchannel_set.values(
        "imaging_channel__name"
    )[im_idx]["imaging_channel__name"]
    return c


def test():
    args = {
        "experiment_name": "20240229_BYxDHY",
        "pos_idx": 0,
        "t_idx": 20,
        "z_idx": None,
        "im_idx": 0,
        "poll_freq_seconds": 60,
    }
    wait_on_images(**args)


def main(**kwargs):
    wait_on_images(**kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wait until local raw images exist for a given set of indexes."
    )

    parser.add_argument(
        "--test", action="store_true", help="Run tests (ignores filenames)"
    )

    parser.add_argument(
        "experiment_name",
        type=str,
        help="Name of the experiment to wait on images for.",
    )
    parser.add_argument(
        "--pos_idx", "-p", type=int, help="Position index of the image to find."
    )
    parser.add_argument(
        "--im_idx", "-c", type=int, help="Image index of the image to find."
    )
    parser.add_argument(
        "--t_idx", "-t", type=int, help="Time index of the image to find."
    )
    parser.add_argument(
        "--z_idx", "-z", type=int, default=None, help="Z index of the image to find."
    )
    parser.add_argument(
        "--raw_dir", type=str, default=None, help="Local raw-images directory."
    )
    parser.add_argument(
        "--poll_freq_seconds",
        type=int,
        default=60,
        help="Frequency to check for images.",
    )
    args = parser.parse_args()

    cl_args = parser.parse_args()
    cl_args = vars(cl_args)  # Turn this into a dictionary
    ## remove the variables that change behavior
    testing = cl_args.pop("test")

    if testing:  # ignore everything else
        quiet_conntect()
        test()
        exit()
    else:
        args = {}
    ## Update the arguments with any CL arguments that are not None
    args.update({k: v for k, v in cl_args.items() if v is not None})
    ## Check for any missing arguments
    reqs, opts = get_function_args(wait_on_images)
    assert all(
        [k in args for k in reqs]
    ), f"Missing arguments: {set(reqs)-set(args.keys())}"
    ## Remove any arguments that are not needed
    args = {k: v for k, v in args.items() if k in reqs + opts}
    quiet_conntect()
    main(**args)
