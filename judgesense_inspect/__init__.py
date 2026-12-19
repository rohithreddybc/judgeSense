"""JudgeSense as Inspect tasks."""

from .tasks import (
    judgesense,
    judgesense_coherence,
    judgesense_factuality,
    judgesense_preference,
    judgesense_relevance,
)

__all__ = [
    "judgesense",
    "judgesense_coherence",
    "judgesense_factuality",
    "judgesense_preference",
    "judgesense_relevance",
]
