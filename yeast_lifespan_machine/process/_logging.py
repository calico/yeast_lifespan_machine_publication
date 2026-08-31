"""Minimal logging configuration for the process package.

Provides a self-contained logging helper (replacing one that is not part of
the public release). Modules call ``configure_logging()`` once at import, then
use ``logging.getLogger(__name__)`` as usual.
"""

import logging

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging if it has not been configured already."""
    logging.basicConfig(level=level, format=_LOG_FORMAT)
