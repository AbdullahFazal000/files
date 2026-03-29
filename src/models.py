"""
utils/models.py
---------------
Pure-Python dataclasses used throughout the Phase 2 pipeline.
No database dependencies; safe to import anywhere.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional


# ─────────────────────────────────────────────────────────────
# Raw input
# ─────────────────────────────────────────────────────────────

@dataclass
class MemoryChunk:
    id: int
    user_id: int
    session_id: Optional[str]
    timestamp: datetime
    participants: List[str]
    content_type: str
    raw_content: str
    initial_salience: float
    refined_salience: Optional[float]
    metadata: dict = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────
# Extracted entities
# ─────────────────────────────────────────────────────────────

VALID_ENTITY_TYPES = frozenset({
    "person", "project", "organization",
    "tool", "technology", "topic", "task",
})

VALID_ROLES = frozenset({
    "participant", "subject", "organizer", "mentioned", "owner",
})

VALID_EVENT_TYPES = frozenset({
    "decision", "meeting", "task", "discussion", "milestone", "other",
})


@dataclass
class ExtractedEntity:
    name: str
    normalized_name: str
    entity_type: str        # must be in VALID_ENTITY_TYPES
    role_in_event: str      # must be in VALID_ROLES


# ─────────────────────────────────────────────────────────────
# Semantic processor output
# ─────────────────────────────────────────────────────────────

@dataclass
class SemanticOutput:
    chunk_id: int
    entities: List[ExtractedEntity]
    event_candidates: List[str]     # event titles suggested by LLM
    event_type: str                 # classified by LLM: decision | meeting | task | discussion | milestone | other
    relationships: List[dict]       # {"subject": str, "predicate": str, "object": str}
    refined_salience: float
    summary: str


# ─────────────────────────────────────────────────────────────
# Event candidate (before DB insertion)
# ─────────────────────────────────────────────────────────────

@dataclass
class EventCandidate:
    title: str
    summary: str
    event_type: str             # must be in VALID_EVENT_TYPES
    start_time: Optional[datetime]
    salience_score: float
    entities: List[ExtractedEntity]
    source_chunk_id: int