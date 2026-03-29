"""
modules/event_detector.py
--------------------------
Decides whether a MemoryChunk's SemanticOutput meets the salience threshold
to become an event, then builds the EventCandidate from LLM-produced fields.

No hardcoded keyword classifiers. event_type and title come entirely
from the LLM output stored in SemanticOutput.

Public API
----------
    detector = EventDetector()
    candidate = detector.detect(chunk, semantic_output)
    # returns EventCandidate or None
"""

from __future__ import annotations

from typing import Optional

from src.db.connection import transaction
from src.utils.logger import get_logger
from src.models import EventCandidate, MemoryChunk, SemanticOutput, VALID_EVENT_TYPES

log = get_logger("event_detector")


class EventDetector:
    def __init__(self):
        self._threshold_cache: dict[int, float] = {}

    # ----------------------------------------------------------
    # Public
    # ----------------------------------------------------------

    def detect(
        self,
        chunk: MemoryChunk,
        semantic_output: SemanticOutput,
    ) -> Optional[EventCandidate]:
        """
        Return an EventCandidate if refined_salience meets the user's threshold,
        otherwise return None.

        event_type and title are taken directly from the LLM output — no
        keyword matching is performed here.
        """
        threshold = self._get_threshold(chunk.user_id)

        if semantic_output.refined_salience < threshold:
            log.debug(
                f"chunk {chunk.id}: salience={semantic_output.refined_salience:.4f} "
                f"< threshold={threshold} — no event created."
            )
            return None

        # Title: use the first LLM-suggested candidate, or fall back to summary excerpt
        if semantic_output.event_candidates:
            title = semantic_output.event_candidates[0]
        else:
            # Truncate summary to 80 chars as a last resort title
            title = semantic_output.summary[:80].rstrip() + (
                "…" if len(semantic_output.summary) > 80 else ""
            )

        # event_type comes from the LLM; clamp to valid set defensively
        event_type = semantic_output.event_type
        if event_type not in VALID_EVENT_TYPES:
            log.debug(
                f"chunk {chunk.id}: unknown event_type '{event_type}' → 'other'."
            )
            event_type = "other"

        candidate = EventCandidate(
            title=title,
            summary=semantic_output.summary,
            event_type=event_type,
            start_time=chunk.timestamp,
            salience_score=semantic_output.refined_salience,
            entities=semantic_output.entities,
            source_chunk_id=chunk.id,
        )

        log.info(
            f"chunk {chunk.id}: event created — "
            f"type='{event_type}', title='{title}'"
        )
        return candidate

    # ----------------------------------------------------------
    # Private
    # ----------------------------------------------------------

    def _get_threshold(self, user_id: int) -> float:
        if user_id in self._threshold_cache:
            return self._threshold_cache[user_id]
        try:
            with transaction() as cur:
                cur.execute(
                    "SELECT salience_threshold FROM user_preferences WHERE user_id = %s",
                    (user_id,),
                )
                row = cur.fetchone()
                val = float(row["salience_threshold"]) if row else 0.6
        except Exception as exc:
            log.warning(f"Could not load salience_threshold: {exc}. Using default 0.6.")
            val = 0.6
        self._threshold_cache[user_id] = val
        return val