"""
modules/entity_extractor.py
----------------------------
Extracts entities from a MemoryChunk exclusively via Ollama (local LLM).

No hardcoded vocabularies. No rule-based fallback.
If Ollama is unavailable or returns unparseable output, an exception is
raised and the QueueWorker marks the chunk for retry.

Public API
----------
    extractor = EntityExtractor(model="mistral")
    entities  = extractor.extract(chunk)   # → List[ExtractedEntity]
"""

from __future__ import annotations

import json
import re
from typing import List

from src.utils.logger import get_logger
from src.models import ExtractedEntity, MemoryChunk, VALID_ENTITY_TYPES, VALID_ROLES

log = get_logger("entity_extractor")

# ──────────────────────────────────────────────────────────────
# LLM prompt
# ──────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an entity extraction assistant for a knowledge-graph pipeline.

Given a text message and a list of participant names, extract ALL entities mentioned
and return ONLY a JSON array. Extract as many entities as are genuinely present.

Each element must have exactly these fields:
  "name"            : the entity exactly as it appears in the text
  "normalized_name" : lowercase, trimmed, punctuation removed, spaces collapsed
  "entity_type"     : one of person | project | organization | tool | technology | topic | task
  "role_in_event"   : one of participant | subject | organizer | mentioned | owner

Classification rules:
- Every name in the participants list → entity_type "person", role "participant"
- Software, databases, frameworks, libraries → "tool"
- Product names, codebases, system names → "project"
- Companies, teams, institutions → "organization"
- Hardware, protocols, infrastructure → "technology"
- Abstract themes, concepts, domains → "topic"
- Concrete action items assigned to someone → "task"

IMPORTANT:
- Return ONLY the raw JSON array. No explanation, no markdown fences, no prose.
- If the model returns negated tools (e.g. "don't use MongoDB"), still extract MongoDB
  as an entity with role "mentioned" so it is recorded in the knowledge graph.
- Do not invent entities that are not in the text.
"""


# ──────────────────────────────────────────────────────────────
# Main class
# ──────────────────────────────────────────────────────────────

class EntityExtractor:
    def __init__(self, model: str = "mistral"):
        self.model = model
        try:
            import ollama
            # Verify Ollama is reachable and the model is loaded
            ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": "ping"}],
            )
            self._client = ollama
            log.info(f"EntityExtractor: Ollama ready (model='{self.model}').")
        except Exception as exc:
            raise RuntimeError(
                f"EntityExtractor: Ollama is not available (model='{self.model}'). "
                f"Make sure Ollama is running and the model is pulled.\n"
                f"  Run: ollama serve\n"
                f"  Run: ollama pull {self.model}\n"
                f"  Error: {exc}"
            )

    # ──────────────────────────────────────────────────────────
    # Public
    # ──────────────────────────────────────────────────────────

    def extract(self, chunk: MemoryChunk) -> List[ExtractedEntity]:
        """
        Call Ollama and return a deduplicated list of ExtractedEntity objects.
        Raises on failure — caller (QueueWorker) handles retry logic.
        """
        user_msg = (
            f"Participants: {json.dumps(chunk.participants)}\n\n"
            f"Message:\n{chunk.raw_content}"
        )

        response = self._client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
        )

        raw = response["message"]["content"].strip()
        # Strip markdown fences that some local models add despite instructions
        raw = re.sub(r"```(?:json)?", "", raw).strip(" `\n")

        try:
            items = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"EntityExtractor: Ollama returned invalid JSON for chunk {chunk.id}.\n"
                f"Raw response: {raw[:300]}\n"
                f"Error: {exc}"
            )

        entities = [self._parse_item(it) for it in items]
        entities = [e for e in entities if e is not None]

        if not entities:
            raise ValueError(
                f"EntityExtractor: Ollama returned 0 valid entities for chunk {chunk.id}. "
                f"Raw: {raw[:300]}"
            )

        log.debug(f"Ollama extracted {len(entities)} entities from chunk {chunk.id}.")
        return self._deduplicate(entities)

    # ──────────────────────────────────────────────────────────
    # Private
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _parse_item(item: dict) -> ExtractedEntity | None:
        """Parse one JSON element into an ExtractedEntity, or return None if malformed."""
        try:
            name            = item["name"]
            normalized_name = item["normalized_name"]
            entity_type     = item.get("entity_type", "topic")
            role_in_event   = item.get("role_in_event", "mentioned")

            # Clamp to valid values rather than dropping the entity entirely
            if entity_type not in VALID_ENTITY_TYPES:
                log.debug(f"  Unknown entity_type '{entity_type}' → clamped to 'topic'.")
                entity_type = "topic"
            if role_in_event not in VALID_ROLES:
                log.debug(f"  Unknown role '{role_in_event}' → clamped to 'mentioned'.")
                role_in_event = "mentioned"

            # Normalise the normalized_name defensively
            normalized_name = re.sub(r"[^\w\s]", "", normalized_name.lower().strip())
            normalized_name = re.sub(r"\s+", " ", normalized_name).strip()

            if not name or not normalized_name:
                return None

            return ExtractedEntity(
                name=name,
                normalized_name=normalized_name,
                entity_type=entity_type,
                role_in_event=role_in_event,
            )
        except (KeyError, AttributeError, TypeError):
            return None

    @staticmethod
    def _deduplicate(entities: List[ExtractedEntity]) -> List[ExtractedEntity]:
        """Keep first occurrence of each (normalized_name, entity_type) pair."""
        seen: set = set()
        result = []
        for e in entities:
            key = (e.normalized_name, e.entity_type)
            if key not in seen:
                seen.add(key)
                result.append(e)
        return result


# ──────────────────────────────────────────────────────────────
# Kept for use in tests only — not used anywhere in the pipeline
# ──────────────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text