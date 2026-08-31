"""Async engine + session factory for the YLM FastAPI surface.

Connects to a local MySQL server with plain username/password auth via
mysql+aiomysql://, driven by the ``YLM_DB_*`` environment variables. This is
how the bundled Docker stack (docker-compose.publication.yml) reaches its MySQL
container. SQLAlchemy owns pooling with pool_pre_ping + pool_recycle.

Independent of the sync Django ORM path (database/ylm/settings.py, the plain
mysql backend), which remains in use by the dashboard, notebooks, acquisition,
pipelines, and maintenance scripts.
"""
from __future__ import annotations

import logging
import os
from typing import AsyncIterator, Optional

from sqlalchemy import text
from sqlalchemy.engine.url import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from yeast_lifespan_machine.database.sqlalchemy.base import Base

logger = logging.getLogger(__name__)

DB_NAME = "experiments"
DB_HOST_DEFAULT = "127.0.0.1"
DB_PORT_DEFAULT = 3306

_engine: Optional[AsyncEngine] = None
_sessionmaker: Optional[async_sessionmaker[AsyncSession]] = None


def _build_url() -> URL:
    """Build the local MySQL connection URL from the ``YLM_DB_*`` env vars."""
    return URL.create(
        drivername="mysql+aiomysql",
        username=os.getenv("YLM_DB_USER", "root"),
        password=os.getenv("YLM_DB_PASSWORD"),
        host=os.getenv("YLM_DB_HOST", DB_HOST_DEFAULT),
        port=int(os.getenv("YLM_DB_PORT", str(DB_PORT_DEFAULT))),
        database=os.getenv("YLM_DB_NAME", DB_NAME),
    )


async def init_engine() -> AsyncEngine:
    """Build the async engine. Call once at FastAPI startup."""
    global _engine, _sessionmaker
    if _engine is not None:
        return _engine

    url = _build_url()
    _engine = create_async_engine(
        url,
        pool_size=10,
        max_overflow=20,
        pool_timeout=30,
        pool_recycle=1800,
        pool_pre_ping=True,
    )
    _sessionmaker = async_sessionmaker(_engine, expire_on_commit=False)
    logger.info(
        "SQLAlchemy async engine initialized (host=%s port=%s db=%s)",
        url.host, url.port, url.database,
    )

    if os.getenv("YLM_SA_SCHEMA_CHECK") == "1":
        # Import models so Base.metadata is populated before the parity check.
        from yeast_lifespan_machine.database.sqlalchemy import models  # noqa: F401
        await _check_schema_parity(_engine)

    return _engine


async def _check_schema_parity(engine: AsyncEngine) -> None:
    """Compare each SQLAlchemy table's columns against INFORMATION_SCHEMA.

    Collects all problems and raises a single error at the end so a first
    mismatch doesn't hide the rest. Extra DB columns not modeled are warnings.
    """
    errors: list[str] = []
    async with engine.connect() as conn:
        for table in Base.metadata.sorted_tables:
            rows = await conn.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = DATABASE() AND table_name = :t"
                ),
                {"t": table.name},
            )
            db_cols = {r[0] for r in rows}
            if not db_cols:
                errors.append(f"  - table {table.name!r}: not found in DB")
                continue
            model_cols = {c.name for c in table.columns}
            missing = model_cols - db_cols
            if missing:
                errors.append(
                    f"  - table {table.name!r}: model columns missing from DB: "
                    f"{sorted(missing)}"
                )
            extra = db_cols - model_cols
            if extra:
                logger.warning(
                    "Schema-parity: table %r has DB columns not modeled: %s",
                    table.name, sorted(extra),
                )
    if errors:
        raise RuntimeError(
            "Schema-parity check failed:\n" + "\n".join(errors)
        )
    logger.info(
        "Schema-parity check passed (%d tables)", len(Base.metadata.sorted_tables)
    )


async def dispose_engine() -> None:
    """Tear down the engine. Call at FastAPI shutdown."""
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _sessionmaker = None
        logger.info("SQLAlchemy async engine disposed")


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: `session: AsyncSession = Depends(get_session)`."""
    if _sessionmaker is None:
        raise RuntimeError("init_engine() has not been called")
    async with _sessionmaker() as session:
        yield session
