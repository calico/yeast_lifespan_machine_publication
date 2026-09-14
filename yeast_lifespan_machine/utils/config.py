'''
Tools for loading configuations.
These should be stored in json file @ yeast_lifespan_machine/config.json
'''

import os.path as osp
import os
import json


def get_config_path():
    '''
    Get path of configuration files on this system.
    '''
    config_path = osp.join(
        osp.dirname( # yeast_lifespan_machine
            osp.dirname( #utils
                __file__
                )
            ),
        'config.json'
        )
    assert osp.exists(config_path), (
        f'Could not find configuration @ {config_path}')
    return config_path


def get_config():
    '''
    Load configuration options.
    '''
    with open(get_config_path()) as fin:
        config = json.load(fin)
    return config

def detect_colab():
    if os.getenv('COLAB_RELEASE_TAG'):
        return True
    else:
        return False

CONFIG = get_config()

# Absolute repo root (parent of the yeast_lifespan_machine package) and the
# repo-local data/ folder. Storage defaults live under data/ so the acquisition
# GUI / demo never write outside the repo (e.g. never ~/Desktop).
REPO_ROOT = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
DATA_DIR = osp.join(REPO_ROOT, "data")


def acq_demo_storage():
    """Local storage dir for the acquisition GUI/demo (env override or data/)."""
    return os.environ.get("YLM_ACQ_STORAGE", osp.join(DATA_DIR, "acq_demo"))


def acq_demo_net_storage():
    """Network storage mount for the acquisition GUI/demo (env override or data/).

    Defaults to the pipeline's raw-tif input dir (data/raw_tifs) so acquired
    images land where the processing pipeline reads them.
    """
    return os.environ.get("YLM_ACQ_NET_STORAGE", osp.join(DATA_DIR, "raw_tifs"))


def image_statistics_dir():
    """Directory for per-catcher time-lapse image-statistics parquet output.

    Honors ``YLM_IMAGE_STATISTICS_DIR``, then the ``IMAGE_STATISTICS_DIR``
    config.json value, else ``data/image_statistics``. Defaults under data/ so
    the output lands in the host-mounted ``./data:/usr/src/data`` volume, like
    the other pipeline outputs.
    """
    env = os.environ.get("YLM_IMAGE_STATISTICS_DIR")
    if env:
        return env
    cfg = CONFIG.get("IMAGE_STATISTICS_DIR")
    if cfg:
        return cfg if osp.isabs(cfg) else osp.join(REPO_ROOT, cfg.lstrip("./"))
    return osp.join(DATA_DIR, "image_statistics")


def fluorescent_data_dir():
    """Directory holding per-experiment processed fluorescent-measurement parquet files.

    Honors ``YLM_FLUORESCENT_DATA_DIR``, then the ``FLUORESCENT_DATA_DIR``
    config.json value, else ``data/fluorescent_data``. This is the default
    location the fluorescent-dataset loader / heatmap tools read from; files live
    under ``<dir>/<experiment_name>/<experiment_name>.parquet``. Defaults under
    data/ so the file lands in the host-mounted ``./data:/usr/src/data`` volume,
    like the other pipeline outputs.
    """
    env = os.environ.get("YLM_FLUORESCENT_DATA_DIR")
    if env:
        return env
    cfg = CONFIG.get("FLUORESCENT_DATA_DIR")
    if cfg:
        return cfg if osp.isabs(cfg) else osp.join(REPO_ROOT, cfg.lstrip("./"))
    return osp.join(DATA_DIR, "fluorescent_data")


def cv_weights_dir():
    """Directory holding the CV model weights (env override or data/cv_weights).

    Defaults under data/ (not the package tree) so the weights live in the
    host-mounted `./data:/usr/src/data` volume: they are fetched onto the host
    (see bin/fetch_artifacts.py) and appear in the pipeline-api container via the
    mount, without being baked into the image or committed to git.
    """
    return os.environ.get("YLM_CV_WEIGHTS_DIR", osp.join(DATA_DIR, "cv_weights"))


VERBOSE = bool(os.getenv("VERBOSE", False))
LOCAL_DEV = bool(os.getenv("LOCAL_DEV", False))
IS_COLAB = detect_colab()
