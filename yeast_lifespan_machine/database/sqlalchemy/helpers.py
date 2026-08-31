"""Pure helpers used by the SQLAlchemy services.

Keep this module free of Django imports so it can be loaded without the
Django app registry.
"""
import base64
from io import BytesIO

import numpy as np


def string_to_array(byte_string: str) -> np.ndarray:
    """Decode a compressed-numpy-as-base64-ASCII text column into a numpy array.

    Mirrors database.ylm.models.string_to_array — duplicated here to avoid
    importing the Django models module (which requires django.setup()).
    """
    for _, v in np.load(
        BytesIO(base64.decodebytes(byte_string.encode("ascii")))
    ).items():
        return v


def array_to_string(array: np.ndarray) -> str:
    """Encode a numpy array as a base64 ASCII string for the compressed
    numpy text columns.

    Inverse of `string_to_array`. Mirrors `database.ylm.models.array_to_string`.
    """
    buffer = BytesIO()
    np.savez_compressed(buffer, array)
    return base64.encodebytes(buffer.getbuffer()).decode("ascii")
