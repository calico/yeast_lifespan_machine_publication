"""Retry helpers for transient YLM Cloud SQL contention.

Usage:
    from yeast_lifespan_machine.process.db_retry import retry_on_db_contention

    @retry_on_db_contention
    def register_processing_data(...):
        ...
        cpd.save()
        ...
"""

import functools
import logging
import random
import time

from django.db.utils import OperationalError as DjangoOperationalError
from pymysql.err import OperationalError as PyMySQLOperationalError

logger = logging.getLogger(__name__)

# Errors worth inspecting for transient contention codes. The Django ORM
# (cpd.save()) wraps the driver's pymysql error in its own
# django.db.utils.OperationalError, which is NOT a subclass of pymysql's —
# so we must catch both, otherwise the retry loop never engages on ORM saves.
_RETRYABLE_DB_ERRORS = (DjangoOperationalError, PyMySQLOperationalError)


# MySQL error codes worth retrying with backoff.
# 1205: Lock wait timeout exceeded
# 1213: Deadlock found when trying to get lock
_TRANSIENT_MYSQL_ERROR_CODES = {1205, 1213}

# Exponential backoff schedule. Total max wait across 4 attempts:
# ~5 + ~15 + ~45 + ~120 = ~185s before giving up. Picked so that a
# contending writer holding a row lock for up to ~3 min finishes and
# releases before the retry exhausts — most actual contention windows
# we've seen are <60s.
_BACKOFF_DELAYS_SECONDS = (5, 15, 45, 120)


def _is_transient_db_error(exc: BaseException) -> bool:
    """True iff `exc` is an OperationalError (Django ORM wrapper or raw
    pymysql) whose first arg is one of the codes in
    _TRANSIENT_MYSQL_ERROR_CODES. Django copies the driver's args onto its
    wrapper, so `args[0]` holds the MySQL code in both cases.

    Lives separately so callers can use the same predicate when they
    want to do their own custom retry/log strategy without the
    decorator (e.g., for one-shot save() calls outside this module)."""
    return (
        isinstance(exc, _RETRYABLE_DB_ERRORS)
        and len(exc.args) > 0
        and exc.args[0] in _TRANSIENT_MYSQL_ERROR_CODES
    )


def retry_on_db_contention(fn):
    """Decorator: retry `fn` on transient MySQL contention errors with
    exponential backoff + jitter. Re-raises non-transient errors
    immediately so we don't mask real bugs.

    Jitter is critical: without it, multiple tasks that all hit the
    same contention at t=0 would all retry at t=5s, re-contending in
    the same wave. Adding random jitter (50% of the base delay) breaks
    that synchrony so retries spread out.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        last_exc = None
        for attempt, base_delay in enumerate(_BACKOFF_DELAYS_SECONDS):
            try:
                return fn(*args, **kwargs)
            except _RETRYABLE_DB_ERRORS as exc:
                if not _is_transient_db_error(exc):
                    raise
                last_exc = exc
                # Skip the sleep on the last attempt — we're about to
                # exit the loop and re-raise either way.
                if attempt == len(_BACKOFF_DELAYS_SECONDS) - 1:
                    break
                sleep_for = base_delay + random.uniform(0, base_delay / 2)
                logger.warning(
                    "%s: MySQL contention (error %d); retry %d/%d in %.1fs",
                    fn.__name__,
                    exc.args[0],
                    attempt + 1,
                    len(_BACKOFF_DELAYS_SECONDS),
                    sleep_for,
                )
                time.sleep(sleep_for)
        # All attempts exhausted — re-raise the most recent transient
        # error so the worker's normal failure path surfaces it (Cloud
        # Batch task FAILED, reconcile CF picks it up, email sent).
        logger.error(
            "%s: MySQL contention persisted across %d attempts; giving up",
            fn.__name__,
            len(_BACKOFF_DELAYS_SECONDS),
        )
        raise last_exc

    return wrapper
