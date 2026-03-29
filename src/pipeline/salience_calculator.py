"""
modules/salience_calculator.py
-------------------------------
Computes refined_salience for a MemoryChunk.

No hardcoded keyword lists. Salience is driven by:

  1. initial_salience     — base score set by Phase 1
  2. llm_salience_boost   — Ollama scores how important the chunk is (0.0–1.0)
                            and we blend it with the initial score
  3. tracked_entity_boost — entities the user has explicitly marked as important
                            (read from the tracked_entities DB table)
  4. participant_boost    — more participants = higher importance signal
  5. recency_boost        — chunks from the last 24 h get a small bump

Public API
----------
    calc = SalienceCalculator(model="mistral")
    score = calc.compute(chunk, extracted_entities)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import List

from src.db.connection import transaction
from src.utils.logger import get_logger
from src.models import ExtractedEntity, MemoryChunk

log = get_logger("salience_calculator")

# ──────────────────────────────────────────────────────────────
# Weights (no vocabulary — only structural signals)
# ──────────────────────────────────────────────────────────────
_LLM_SALIENCE_WEIGHT    = 0.40   # how much the LLM score contributes
_MAX_TRACKED_BOOST      = 0.30   # cap on tracked-entity contribution
_MAX_PARTICIPANT_BOOST  = 0.15   # full boost for 3+ participants
_RECENCY_BOOST          = 0.05   # chunk is < 24 h old
_SCORE_CEILING          = 1.00

# ──────────────────────────────────────────────────────────────
# LLM prompt for salience scoring
# ──────────────────────────────────────────────────────────────
_SALIENCE_SYSTEM = """You are a salience scoring assistant for a personal memory system.

Given a message, return ONLY a JSON object with one key:
  "salience": <float between 0.0 and 1.0>

Scoring guide:
  0.9 – 1.0 : Firm decision, hard deadline, major milestone, critical blocker
  0.7 – 0.8 : Action item assigned, meeting scheduled, strong proposal
  0.5 – 0.6 : Open discussion, question, soft suggestion
  0.3 – 0.4 : Informational update, minor note, follow-up reminder
  0.1 – 0.2 : Small talk, acknowledgment, low-value filler

Return ONLY the raw JSON object. No markdown, no explanation.
"""


class SalienceCalculator:
    def __init__(self, model: str = "mistral"):
        self.model    = model
        self._tracked: dict[str, float] | None = None  # lazy-loaded per instance
        self._client  = None

        try:
            import ollama
            ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": "ping"}],
            )
            self._client = ollama
            log.info(f"SalienceCalculator: Ollama ready (model='{self.model}').")
        except Exception as exc:
            raise RuntimeError(
                f"SalienceCalculator: Ollama is not available (model='{self.model}'). "
                f"Run: ollama serve && ollama pull {self.model}\nError: {exc}"
            )

    # ----------------------------------------------------------
    # Public
    # ----------------------------------------------------------

    def compute(self, chunk: MemoryChunk, entities: List[ExtractedEntity]) -> float:
        score = chunk.initial_salience

        # 1. LLM salience score — blended in with a weight
        llm_score = self._llm_salience(chunk)
        llm_boost = llm_score * _LLM_SALIENCE_WEIGHT
        score += llm_boost
        log.debug(
            f"  chunk {chunk.id}: llm_salience={llm_score:.2f} → boost +{llm_boost:.2f}"
        )

        # 2. Tracked-entity boost (data-driven from DB, not hardcoded)
        tracked  = self._get_tracked_entities(chunk.user_id)
        te_boost = self._tracked_entity_boost(entities, tracked)
        score   += te_boost
        if te_boost:
            log.debug(f"  chunk {chunk.id}: tracked_entity_boost +{te_boost:.2f}")

        # 3. Participant boost
        p_boost = self._participant_boost(chunk.participants)
        score  += p_boost
        if p_boost:
            log.debug(f"  chunk {chunk.id}: participant_boost +{p_boost:.2f}")

        # 4. Recency boost
        r_boost = self._recency_boost(chunk.timestamp)
        score  += r_boost
        if r_boost:
            log.debug(f"  chunk {chunk.id}: recency_boost +{r_boost:.2f}")

        final = min(round(score, 4), _SCORE_CEILING)
        log.info(
            f"chunk {chunk.id}: initial={chunk.initial_salience:.2f} → refined={final:.4f}"
        )
        return final

    # ----------------------------------------------------------
    # LLM salience scoring
    # ----------------------------------------------------------

    def _llm_salience(self, chunk: MemoryChunk) -> float:
        """Ask Ollama to score how important this chunk is. Returns 0.0–1.0."""
        try:
            response = self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SALIENCE_SYSTEM},
                    {"role": "user",   "content": chunk.raw_content},
                ],
            )
            import re
            raw = response["message"]["content"].strip()
            raw = re.sub(r"```(?:json)?", "", raw).strip(" `\n")
            data = json.loads(raw)
            score = float(data["salience"])
            # Clamp to valid range
            return max(0.0, min(1.0, score))
        except Exception as exc:
            log.warning(
                f"  chunk {chunk.id}: LLM salience scoring failed ({exc}). "
                f"Using 0.0 boost."
            )
            return 0.0

    # ----------------------------------------------------------
    # Structural signal helpers (no hardcoded vocabulary)
    # ----------------------------------------------------------

    def _get_tracked_entities(self, user_id: int) -> dict[str, float]:
        """
        Load {normalized_name: boost_value} from the tracked_entities table.
        Cached per SalienceCalculator instance (lives for one pipeline run).
        """
        if self._tracked is not None:
            return self._tracked

        result: dict[str, float] = {}
        try:
            with transaction() as cur:
                cur.execute(
                    "SELECT normalized_name, boost_value "
                    "FROM tracked_entities WHERE user_id = %s",
                    (user_id,),
                )
                for row in cur.fetchall():
                    result[row["normalized_name"]] = row["boost_value"]
        except Exception as exc:
            log.warning(f"Could not load tracked_entities: {exc}. No entity boosts applied.")

        self._tracked = result
        return result

    @staticmethod
    def _tracked_entity_boost(
        entities: List[ExtractedEntity],
        tracked: dict[str, float],
    ) -> float:
        total = 0.0
        seen: set = set()
        for e in entities:
            if e.normalized_name in tracked and e.normalized_name not in seen:
                total += tracked[e.normalized_name]
                seen.add(e.normalized_name)
        return min(total, _MAX_TRACKED_BOOST)

    @staticmethod
    def _participant_boost(participants: List[str]) -> float:
        n = len(participants)
        if n >= 3:
            return _MAX_PARTICIPANT_BOOST
        if n == 2:
            return _MAX_PARTICIPANT_BOOST * 0.5
        return 0.0

    @staticmethod
    def _recency_boost(ts: datetime) -> float:
        now = datetime.now(tz=timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        delta_hours = (now - ts).total_seconds() / 3600
        return _RECENCY_BOOST if delta_hours <= 24 else 0.0