"""
Router for metadata search endpoint.
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.database.sqlalchemy import get_session

from ..lifespan_models import SearchResult, SampleItem
from ..services import experiment_service

router = APIRouter(prefix="/api/search", tags=["search"])


@router.get("", response_model=SearchResult)
async def search(
    q: str = Query(
        default="",
        description="Space-separated search terms (all AND'd, each must match in at least one category)",
    ),
    strain: str = Query(
        default="",
        description="Strain name search (prefix match, space-separated terms AND'd)",
    ),
    genotype: str = Query(
        default="",
        description="Genotype search (substring match, space-separated terms AND'd)",
    ),
    media: str = Query(
        default="",
        description="Media recipe search (substring match, space-separated terms AND'd)",
    ),
    gene: str = Query(
        default="",
        description="Gene name search (substring match, space-separated terms AND'd)",
    ),
    version_view: str = Query(
        default="all",
        pattern="^(all|latest|first)$",
    ),
    max_channels: int = Query(
        default=100,
        ge=1,
        le=500,
        description="Max matched channels before returning experiments only",
    ),
    session: AsyncSession = Depends(get_session),
):
    """Search across strain names, genotypes, genes, and media recipes."""
    result = await experiment_service.search_experiments_and_samples(
        session,
        query=q,
        version_view=version_view,
        max_channels=max_channels,
        strain=strain,
        genotype=genotype,
        media=media,
        gene=gene,
    )
    return SearchResult(
        experiments=result["experiments"],
        channels=[SampleItem(**c) for c in result["channels"]],
    )
