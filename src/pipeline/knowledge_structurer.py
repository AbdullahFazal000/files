"""
modules/knowledge_structurer.py
--------------------------------
Persists the knowledge graph produced for a single MemoryChunk:

  1. Upserts entities          → entities table
  2. Inserts event             → events table
  3. Links entities to event   → entity_event_links
  4. Links event to chunk      → event_memory_links
  5. Updates memory_chunks     → refined_salience

Public API
----------
    ks = KnowledgeStructurer()
    ks.persist(chunk, semantic_output, event_candidate)
"""

from __future__ import annotations

from typing import Optional

from src.db.connection import transaction
from src.pipeline.entity_normalizer import EntityNormalizer
from src.utils.logger import get_logger
from src.models import EventCandidate, MemoryChunk, SemanticOutput

log = get_logger("knowledge_structurer")


class KnowledgeStructurer:
    def __init__(self):
        self.normalizer = EntityNormalizer()

    # ----------------------------------------------------------
    # Public
    # ----------------------------------------------------------

    def persist(
        self,
        chunk: MemoryChunk,
        semantic_output: SemanticOutput,
        event_candidate: Optional[EventCandidate],
    ) -> None:
        """
        Persist all knowledge-graph artefacts for one processed chunk.
        All DB writes for a single chunk run inside a single transaction
        so partial failures leave the database consistent.
        """
        with transaction() as cur:
            # 1. Upsert entities + collect db ids
            entity_ids: dict[str, int] = {}   # normalized_name → db_id
            for entity in semantic_output.entities:
                db_id = self._upsert_entity(cur, entity, chunk)
                entity_ids[entity.normalized_name] = db_id

            # 2. Update refined_salience on memory_chunks
            cur.execute(
                "UPDATE memory_chunks SET refined_salience = %s WHERE id = %s",
                (semantic_output.refined_salience, chunk.id),
            )
            log.debug(
                f"chunk {chunk.id}: refined_salience={semantic_output.refined_salience:.4f} saved."
            )

            # 3. Insert event (if candidate exists)
            if event_candidate:
                event_id = self._insert_event(cur, event_candidate, chunk)

                # 4. Link entities → event
                for entity in event_candidate.entities:
                    db_id = entity_ids.get(entity.normalized_name)
                    if db_id:
                        self._upsert_entity_event_link(cur, db_id, event_id, entity.role_in_event)

                # 5. Link event → memory chunk
                self._insert_event_memory_link(cur, event_id, chunk.id)

                log.info(
                    f"chunk {chunk.id}: event id={event_id} persisted with "
                    f"{len(event_candidate.entities)} entity links."
                )
            else:
                log.debug(f"chunk {chunk.id}: no event candidate — skipping event insertion.")

    # ----------------------------------------------------------
    # Private helpers  (all accept an open cursor)
    # ----------------------------------------------------------

    @staticmethod
    def _upsert_entity(cur, entity, chunk: MemoryChunk) -> int:
        """
        Upsert entity inside the already-open cursor/transaction.
        Returns the entity's db id.
        """
        # Normaliser runs its own transaction normally; we inline it here
        # to stay within the parent transaction.
        cur.execute(
            """
            SELECT id FROM entities
            WHERE  normalized_name = %s AND entity_type = %s
            """,
            (entity.normalized_name, entity.entity_type),
        )
        row = cur.fetchone()
        if row:
            entity_id = row["id"]
            cur.execute(
                """
                UPDATE entities
                SET    mention_count = mention_count + 1,
                       last_seen     = %s
                WHERE  id = %s
                """,
                (chunk.timestamp, entity_id),
            )
        else:
            cur.execute(
                """
                INSERT INTO entities
                    (name, normalized_name, entity_type, mention_count, last_seen)
                VALUES (%s, %s, %s, 1, %s)
                RETURNING id
                """,
                (
                    entity.name,
                    entity.normalized_name,
                    entity.entity_type,
                    chunk.timestamp,
                ),
            )
            entity_id = cur.fetchone()["id"]
        return entity_id

    @staticmethod
    def _insert_event(cur, candidate: EventCandidate, chunk: MemoryChunk) -> int:
        cur.execute(
            """
            INSERT INTO events
                (user_id, title, summary, event_type, start_time, salience_score)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                chunk.user_id,
                candidate.title,
                candidate.summary,
                candidate.event_type,
                candidate.start_time,
                candidate.salience_score,
            ),
        )
        return cur.fetchone()["id"]

    @staticmethod
    def _upsert_entity_event_link(cur, entity_id: int, event_id: int, role: str) -> None:
        cur.execute(
            """
            INSERT INTO entity_event_links (entity_id, event_id, role)
            VALUES (%s, %s, %s)
            ON CONFLICT (entity_id, event_id, role) DO NOTHING
            """,
            (entity_id, event_id, role),
        )

    @staticmethod
    def _insert_event_memory_link(cur, event_id: int, chunk_id: int) -> None:
        cur.execute(
            """
            INSERT INTO event_memory_links (event_id, memory_chunk_id)
            VALUES (%s, %s)
            ON CONFLICT (event_id, memory_chunk_id) DO NOTHING
            """,
            (event_id, chunk_id),
        )
