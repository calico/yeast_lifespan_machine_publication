import os

import fsspec

from yeast_lifespan_machine.utils import config


TMP_DIR = '/tmp'


def _to_fsspec_url(path):
    """Map a stored path to an fsspec URL (a local path, or a gs:// URL)."""
    if path.startswith('gs://') or os.path.exists(path):
        return path
    return path  # let fsspec try / raise a clear error


def _gcs_storage_options(credentials=None):
    """Build gcsfs storage options, preferring a service-account JSON."""
    if credentials is None:
        credentials = os.environ.get(
            'YLM_GCS_RO_CREDENTIALS',
            config.CONFIG.get('YLM_GCS_RO_CREDENTIALS'),
        )
    if credentials and os.path.exists(credentials):
        return {'token': credentials}
    return {'project': config.CONFIG.get('GCLOUD_PROJECT_ID')}


def localize(path, credentials=None):
    """Return a local file path for ``path``.

    ``path`` may be a local path, a ``gs://`` URI, or a legacy
    ``/data/yeast_lifespan_machine/`` sci-backups path. Remote files are
    downloaded once and cached under :data:`TMP_DIR` (via fsspec's
    ``simplecache``), so repeat loads are cheap. This makes loading from the
    cloud transparent to callers -- they never need to know where the file
    actually lives.
    """
    if not path:
        raise ValueError('No path provided to localize().')
    url = _to_fsspec_url(path)
    if os.path.exists(url):
        return url
    if config.VERBOSE:
        print(f'Localizing {url} -> cache in {TMP_DIR}')
    return fsspec.open_local(
        f'simplecache::{url}',
        simplecache={'cache_storage': TMP_DIR},
        gs=_gcs_storage_options(credentials),
    )
