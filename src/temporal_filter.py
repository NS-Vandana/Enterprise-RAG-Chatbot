"""Qdrant temporal freshness and RBAC payload filter builder."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

from qdrant_client import models


def build_active_rbac_filter(
    user_roles: Sequence[str],
    as_of_iso: str | None = None,
    metadata_prefix: str = "",
) -> models.Filter:
    """Build a Qdrant pre-filter enforcing active status, effective date, and RBAC roles.

    Set metadata_prefix='metadata.' if points were ingested via LangChain.
    """
    prefix = f"{metadata_prefix}." if metadata_prefix and not metadata_prefix.endswith(".") else metadata_prefix
    cutoff = as_of_iso or datetime.now(timezone.utc).date().isoformat()

    return models.Filter(
        must=[
            models.FieldCondition(
                key=f"{prefix}status",
                match=models.MatchValue(value="active"),
            ),
            models.FieldCondition(
                key=f"{prefix}allowed_roles",
                match=models.MatchAny(any=list(user_roles)),
            ),
            models.FieldCondition(
                key=f"{prefix}effective_date",
                range=models.DatetimeRange(lte=cutoff),
            ),
        ]
    )
