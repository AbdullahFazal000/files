"""
modules/semantic_processor.py
------------------------------
Orchestrates entity extraction, salience refinement, relationship building,
and summary generation for a single MemoryChunk.

Everything is driven by Ollama. No rule-based fallbacks.
Failures propagate up to QueueWorker for retry handling.

Public API
----------
    processor = SemanticProcessor(model="mistral")
    output    = processor.process(chunk)   # → SemanticOutput
"""

from __future__ import annotations

import json
import re
from typing import List, Tuple

from src.pipeline.entity_extractor import EntityExtractor
from src.pipeline.salience_calculator import SalienceCalculator
from src.utils.logger import get_logger
from src.models import ExtractedEntity, MemoryChunk, SemanticOutput

log = get_logger("semantic_processor")

# ──────────────────────────────────────────────────────────────
# LLM prompt — relationships + event candidates + summary
# ──────────────────────────────────────────────────────────────

_RELATION_SYSTEM = """You are a knowledge-graph assistant.

Given a message and a list of already-extracted entities, respond ONLY with a JSON object.

The JSON object must have exactly these keys:

{
  "relationships": [
    {"subject": "<entity name>", "predicate": "<verb phrase>", "object": "<entity name>"}
  ],
  "event_candidates": ["<concise event title>"],
  "event_type": "<one of: decision | meeting | task | discussion | milestone | other>",
  "summary": "<one sentence capturing the key point of the message>"
}

Rules:
- Every relationship subject and object must be a name from the provided entities list.
- event_candidates contains 1 or 2 short titles describing what this message represents as an event.
- event_type classifies what kind of event this is:
    decision   → a choice was made or agreed upon
    meeting    → a meeting is being scheduled or referenced
    task       → a concrete action item or assignment
    discussion → an open conversation, question, or proposal
    milestone  → something was completed, shipped, or launched
    other      → does not fit any of the above
- summary must be a single sentence.
- Return ONLY the raw JSON object. No markdown fences, no prose, no explanation.
"""


class SemanticProcessor:
    def __init__(self, model: str = "mistral"):
        self.model               = model
        self.entity_extractor    = EntityExtractor(model=model)
        self.salience_calculator = SalienceCalculator()

        try:
            import ollama
            ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": "ping"}],
            )
            self._client = ollama
            log.info(f"SemanticProcessor: Ollama ready (model='{self.model}').")
        except Exception as exc:
            raise RuntimeError(
                f"SemanticProcessor: Ollama is not available (model='{self.model}'). "
                f"Make sure Ollama is running: ollama serve && ollama pull {self.model}\n"
                f"Error: {exc}"
            )

    # ----------------------------------------------------------
    # Public
    # ----------------------------------------------------------

    def process(self, chunk: MemoryChunk) -> SemanticOutput:
        log.info(f"Processing chunk id={chunk.id} …")

        # Step 1 — Entity extraction (raises on failure)
        entities = self.entity_extractor.extract(chunk)
        log.debug(f"  {len(entities)} entities extracted.")

        # Step 2 — Salience refinement
        refined_salience = self.salience_calculator.compute(chunk, entities)

        # Step 3 — Relationships, event candidates, event type, summary (raises on failure)
        relationships, event_candidates, event_type, summary = self._enrich(chunk, entities)

        return SemanticOutput(
            chunk_id=chunk.id,
            entities=entities,
            event_candidates=event_candidates,
            event_type=event_type,
            relationships=relationships,
            refined_salience=refined_salience,
            summary=summary,
        )

    # ----------------------------------------------------------
    # Ollama enrichment
    # ----------------------------------------------------------

    def _enrich(
        self,
        chunk: MemoryChunk,
        entities: List[ExtractedEntity],
    ) -> Tuple[list, list, str, str]:
        entity_names = [e.name for e in entities]
        user_msg = (
            f"Entities: {json.dumps(entity_names)}\n\n"
            f"Message:\n{chunk.raw_content}"
        )

        response = self._client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": _RELATION_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
        )

        raw = response["message"]["content"].strip()
        raw = re.sub(r"```(?:json)?", "", raw).strip(" `\n")

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"SemanticProcessor: Ollama returned invalid JSON for chunk {chunk.id}.\n"
                f"Raw: {raw[:300]}\nError: {exc}"
            )

        relationships    = data.get("relationships", [])
        event_candidates = data.get("event_candidates", [])
        event_type       = data.get("event_type", "discussion")
        summary          = data.get("summary", "")

        # Validate event_type
        valid_event_types = {"decision", "meeting", "task", "discussion", "milestone", "other"}
        if event_type not in valid_event_types:
            log.debug(f"  Unknown event_type '{event_type}' → clamped to 'discussion'.")
            event_type = "discussion"

        if not summary:
            raise ValueError(
                f"SemanticProcessor: Ollama returned empty summary for chunk {chunk.id}."
            )

        log.debug(
            f"  Ollama: {len(relationships)} relationships, "
            f"event_type='{event_type}', summary ok."
        )
        return relationships, event_candidates, event_type, summary