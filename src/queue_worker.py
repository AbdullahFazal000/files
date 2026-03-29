"""
modules/queue_worker.py
------------------------
Fetches unprocessed memory_chunks and drives the Phase 2 pipeline for each.

All processing is LLM-powered (Ollama). If Ollama is unavailable the worker
will fail at startup — there is no silent fallback.

Pipeline per chunk:
    SemanticProcessor  →  EventDetector  →  KnowledgeStructurer
    → mark chunk as processed

Public API
----------
    worker = QueueWorker(model="mistral")
    worker.run()           # process all pending
    worker.run(limit=10)   # process at most 10
"""

from __future__ import annotations

import traceback
from typing import List, Optional

from src.db.connection import transaction
from src.pipeline.event_detector import EventDetector
from src.pipeline.knowledge_structurer import KnowledgeStructurer
from src.pipeline.semantic_processor import SemanticProcessor
from src.utils.logger import get_logger
from src.models import MemoryChunk

log = get_logger("queue_worker")


class QueueWorker:
    def __init__(self, model: str = "mistral"):
        # SemanticProcessor initialises EntityExtractor and SalienceCalculator
        # internally — all three verify Ollama at startup and raise if unavailable.
        self.semantic_processor   = SemanticProcessor(model=model)
        self.event_detector       = EventDetector()
        self.knowledge_structurer = KnowledgeStructurer()

    # ----------------------------------------------------------
    # Public
    # ----------------------------------------------------------

    def run(self, limit: Optional[int] = None) -> dict:
        """
        Process all pending memory_chunks.
        Returns a summary dict: {processed, failed}.
        """
        chunks = self._fetch_unprocessed(limit)
        log.info(f"Queue worker starting — {len(chunks)} chunks to process.")

        stats = {"processed": 0, "failed": 0}

        for chunk in chunks:
            self._register_in_queue(chunk.id)
            try:
                self._process_chunk(chunk)
                self._mark_done(chunk.id)
                stats["processed"] += 1
            except Exception as exc:
                log.error(f"chunk {chunk.id} failed: {exc}\n{traceback.format_exc()}")
                self._mark_retry(chunk.id, str(exc))
                stats["failed"] += 1

        log.info(
            f"Queue worker finished — "
            f"processed={stats['processed']}, failed={stats['failed']}."
        )
        return stats

    # ----------------------------------------------------------
    # Pipeline execution for one chunk
    # ----------------------------------------------------------

    def _process_chunk(self, chunk: MemoryChunk) -> None:
        log.info(f"─── chunk {chunk.id} ─────────────────────────────────")

        # Layer 3: Semantic understanding (entity extraction + salience + enrichment)
        semantic_output = self.semantic_processor.process(chunk)

        # Layer 4a: Event detection (threshold check + build EventCandidate)
        event_candidate = self.event_detector.detect(chunk, semantic_output)

        # Layer 4b: Persist knowledge graph
        self.knowledge_structurer.persist(chunk, semantic_output, event_candidate)

        # Mark chunk as processed
        self._mark_chunk_processed(chunk.id)

    # ----------------------------------------------------------
    # DB helpers
    # ----------------------------------------------------------

    @staticmethod
    def _fetch_unprocessed(limit: Optional[int]) -> List[MemoryChunk]:
        sql = """
            SELECT id, user_id, session_id, timestamp, participants,
                   content_type, raw_content, initial_salience, refined_salience, metadata
            FROM   memory_chunks
            WHERE  is_processed = FALSE
            ORDER  BY timestamp
        """
        if limit:
            sql += f" LIMIT {int(limit)}"

        with transaction() as cur:
            cur.execute(sql)
            rows = cur.fetchall()

        chunks = []
        for row in rows:
            participants = row["participants"]
            if isinstance(participants, str):
                import json
                participants = json.loads(participants)
            participants = participants or []

            chunks.append(MemoryChunk(
                id=row["id"],
                user_id=row["user_id"],
                session_id=row["session_id"],
                timestamp=row["timestamp"],
                participants=participants,
                content_type=row["content_type"],
                raw_content=row["raw_content"],
                initial_salience=float(row["initial_salience"] or 0.5),
                refined_salience=row["refined_salience"],
                metadata=row["metadata"] or {},
            ))
        return chunks

    @staticmethod
    def _register_in_queue(chunk_id: int) -> None:
        with transaction() as cur:
            cur.execute(
                """
                INSERT INTO processing_queue (memory_chunk_id, status, attempts)
                VALUES (%s, 'processing', 1)
                ON CONFLICT (memory_chunk_id)
                DO UPDATE SET status     = 'processing',
                              attempts   = processing_queue.attempts + 1,
                              updated_at = NOW()
                """,
                (chunk_id,),
            )

    @staticmethod
    def _mark_done(chunk_id: int) -> None:
        with transaction() as cur:
            cur.execute(
                "UPDATE processing_queue SET status = 'done', updated_at = NOW() "
                "WHERE memory_chunk_id = %s",
                (chunk_id,),
            )

    @staticmethod
    def _mark_retry(chunk_id: int, error: str) -> None:
        with transaction() as cur:
            cur.execute(
                "UPDATE processing_queue SET status = 'retry', last_error = %s, updated_at = NOW() "
                "WHERE memory_chunk_id = %s",
                (error[:1000], chunk_id),
            )

    @staticmethod
    def _mark_chunk_processed(chunk_id: int) -> None:
        with transaction() as cur:
            cur.execute(
                "UPDATE memory_chunks SET is_processed = TRUE WHERE id = %s",
                (chunk_id,),
            )