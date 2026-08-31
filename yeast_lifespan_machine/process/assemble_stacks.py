import os
import json
from multiprocessing import Pool
from multiprocessing import TimeoutError as MultiprocessingTimeoutError
import psutil

import numpy as np

import logging

from yeast_lifespan_machine.process._logging import configure_logging

import yeast_lifespan_machine as ylm

# Use YLM's vendored tifffile (a pinned copy of tifffile 2020.7.4) instead
# of the pip-installed package. See find_catchers.py for the rationale.
from yeast_lifespan_machine.utils import tifffile

from yeast_lifespan_machine.process import image_access
from yeast_lifespan_machine.process.utils import get_function_args, expand_json

configure_logging()

logger = logging.getLogger(__name__)

JPG_QUAL = 86
JPGY, JPGX = 144, 144


def stack_catchers(
    experiment_name,
    catcher_locs,
    tif_dir,
    pos_idx,
    t_idx=None,
    z_idx=None,
    im_idx=None,
    version=None,
    num_workers=24,
    rot_k_required=None,
    jpg_patch_size=256,
    jpg_dir=None,
    **kwargs,
):
    ## Assembled stack TIFs go to tif_dir; the per-catcher JPGs go to jpg_dir
    ## (defaults to tif_dir when not provided, preserving the old co-located
    ## layout).
    if jpg_dir is None:
        jpg_dir = tif_dir
    ## Image metadata (shape + camera rotation) from a local-only store
    store = image_access.open_store(experiment_name, **kwargs)
    num_p, num_z, num_c, num_t = store.img_to_bool.shape
    if rot_k_required is None:
        # will require a database query to get the rotation if not provided
        rot_k_required = -1 * store.metadata["camera_rotation"] // 90

    assert isinstance(pos_idx, int), "pos_idx must be an integer"
    if t_idx is None:
        t_idx = slice(None, None, None)
    elif isinstance(t_idx, int):
        t_idx = slice(t_idx, t_idx + 1, None)
    assert isinstance(t_idx, slice), "t_idx must be a slice or an integer"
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

    created_catchers = []
    to_process = [
        {
            "catcher_locs": c,
            "tif_dir": tif_dir,
            "jpg_dir": jpg_dir,
            "experiment_name": experiment_name,
            "pos_idx": pos_idx,
            "t_idx": t_idx,
            "z_idx": z_idx,
            "im_idx": im_idx,
            "version": version,
            "num_t": num_t,
            "num_z": num_z,
            "num_c": num_c,
            "rot_k_required": rot_k_required,
            "jpg_patch_size": jpg_patch_size,
        }
        for c in catcher_locs
    ]
    num_workers = min(num_workers, psutil.cpu_count(logical=True))
    logger.info(f"Using {num_workers} workers to assemble stacks.")
    created_catchers = []
    TIMEOUT = 60 * 5
    with Pool(num_workers) as pool:
        result_iterator = pool.imap(
            _process_catcher,
            to_process,
            chunksize=1,
        )
        while True:
            try:
                created_catchers.append(result_iterator.next(TIMEOUT))
            except StopIteration:
                logger.info("Finished processing all catchers.")
                break
            except MultiprocessingTimeoutError as e:
                pool.terminate()
                raise TimeoutError(
                    f"Processing catcher timed out! No results were available within {TIMEOUT} seconds."
                ) from e
    return created_catchers


def _process_catcher(args):
    """For multiprocessing..."""
    ## These are delayed on purpose to avoid multiprocessing fork issues
    from yeast_lifespan_machine.utils import hyperstack_compression

    catcher_loc = args.get("catcher_locs")
    tif_dir = args.get("tif_dir")
    jpg_dir = args.get("jpg_dir") or tif_dir
    experiment_name = args.get("experiment_name")
    pos_idx = args.get("pos_idx")
    t_idx = args.get("t_idx")
    z_idx = args.get("z_idx")
    im_idx = args.get("im_idx")
    version = args.get("version")
    num_t = args.get("num_t")
    num_z = args.get("num_z")
    num_c = args.get("num_c")
    rot_k_required = args.get("rot_k_required", 0)
    jpg_patch_size = args.get("jpg_patch_size", 256)

    z_ = f"z{'-'.join([str(z) for z in list(range(num_z))[z_idx]])}"
    c_ = f"c{'-'.join([str(c) for c in list(range(num_c))[im_idx]])}"
    _t = list(range(num_t))[t_idx]
    t_ = f"t{_t[0]:04d}-{_t[-1]:04d}"
    if t_idx.step is not None:
        t_ += f"--{t_idx.step}"

    _n = f"{experiment_name}"
    if version is not None:
        _n += f"_v{version}"
    _n += f"_Pos{pos_idx:03d}"

    n = (
        _n
        + f"_x{catcher_loc.get('x_rel', catcher_loc['x']):04d}_y{catcher_loc.get('y_rel', catcher_loc['y']):04d}"
    )
    expected_files = [os.path.join(tif_dir, f"{n}_{z_}_{c_}_t{t:04d}.tif") for t in _t]
    for f in expected_files:
        if not os.path.exists(f):
            raise FileNotFoundError(f"Expected file {f} does not exist.")
    stack = tifffile.imread(expected_files)
    for f in expected_files:
        try:
            os.remove(f)
        except OSError:
            logging.warning(f"File {f} was already deleted")
    assert stack.shape[0] == len(_t), "Stack shape is not correct!"
    stack_basename = f"{n}_{z_}_{c_}_{t_}.tif"
    stack_name = os.path.join(tif_dir, experiment_name, stack_basename)
    os.makedirs(os.path.dirname(stack_name), exist_ok=True)
    ## rotate the stack so that it is consistent across all scopes
    stack = np.rot90(stack, k=rot_k_required, axes=(-2, -1))
    ## save as a tif
    tifffile.imsave(stack_name, stack, compress="LZW", imagej=True)
    ## save as a jpg (written under jpg_dir, which may differ from tif_dir)
    jpg_name = os.path.join(
        jpg_dir, experiment_name, stack_basename.replace(".tif", ".jpg")
    )
    os.makedirs(os.path.dirname(jpg_name), exist_ok=True)
    ## center crop to 144x144
    stack_y, stack_x = stack.shape[-2:]
    jpgy, jpgx = jpg_patch_size, jpg_patch_size
    cropped_stack = stack[
        :,
        :,
        :,  # tzc
        (stack_y - jpgy) // 2 : (stack_y + jpgy) // 2,  # y
        (stack_x - jpgx) // 2 : (stack_x + jpgx) // 2,  # x
    ]
    hyperstack_compression.save_hyperstack_as_jpg(
        hyperstack=hyperstack_compression.eight_bit_by_channel(
            cropped_stack, stack_order="xyczt".upper()
        ),
        jpg_path=jpg_name,
        jpg_quality=JPG_QUAL,
        order="xyczt".upper(),
    )
    return {
        "experiment": experiment_name,
        "pos_idx": pos_idx,
        "name": n,
        "tif_path": stack_name,
        "jpg_path": jpg_name,
        "loc": catcher_loc,
        "version": version,
    }


def test():
    raise NotImplementedError("No test implemented")


def main(json_output=None, **kwargs):
    ## check that all of the arguments are present
    data_dict = stack_catchers(**kwargs)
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
    parser.add_argument("tif_dir", type=str)
    parser.add_argument("pos_idx", type=int)

    parser.add_argument(
        "--catcher_locs", "-c", type=str, help="JSON string/file", default=None
    )

    parser.add_argument("--t_start", type=int, default=None)
    parser.add_argument("--t_end", type=int, default=None)
    parser.add_argument("--t_step", type=int, default=None)

    parser.add_argument("--z_start", type=int, default=None)
    parser.add_argument("--z_end", type=int, default=None)
    parser.add_argument("--z_step", type=int, default=None)

    parser.add_argument("--im_start", type=int, default=None)
    parser.add_argument("--im_end", type=int, default=None)
    parser.add_argument("--im_step", type=int, default=None)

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
        "--version", type=str, help="Version of the catcher patches", default=None
    )
    parser.add_argument(
        "--num_workers", type=int, default=24, help="Number of workers to use"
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

    idx_args = [
        "t_start",
        "t_end",
        "t_step",
        "z_start",
        "z_end",
        "z_step",
        "im_start",
        "im_end",
        "im_step",
    ]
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

    args["z_idx"] = slice(args.pop("z_start"), args.pop("z_end"), args.pop("z_step"))
    args["t_idx"] = slice(args.pop("t_start"), args.pop("t_end"), args.pop("t_step"))
    args["im_idx"] = slice(
        args.pop("im_start"), args.pop("im_end"), args.pop("im_step")
    )

    ## Check for any missing arguments
    reqs, opts = get_function_args(stack_catchers)
    assert all(
        [k in args for k in reqs]
    ), f"Missing arguments: {set(reqs)-set(args.keys())}"
    ## Remove any arguments that are not needed
    args = {k: v for k, v in args.items() if k in reqs + opts}
    ylm.db.connect()
    main(json_output=json_output, **args)
