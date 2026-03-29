"""
modules/entity_normalizer.py
-----------------------------
Resolves alias variants and upserts entities into the `entities` table.

Public API
----------
    normalizer = EntityNormalizer()
    db_id = normalizer.upsert(entity, chunk_timestamp)
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Dict

from src.db.connection import transaction
from src.utils.logger import get_logger
from src.models import ExtractedEntity

log = get_logger("entity_normalizer")

# ──────────────────────────────────────────────────────────────
# Alias map  (add more as needed)
# Each key is a known variant; value is the canonical normalized name.
# ──────────────────────────────────────────────────────────────
_ALIAS_MAP: Dict[str, str] = {
    "amaan shaikh": "amaan",
    "abrar ahmed":  "abrar",
    "abdullah khan":"abdullah",
    "postgres":     "postgresql",
    "pg":           "postgresql",
    "pgvec":        "pgvector",
    "echo mind":    "echomind",
    "echo-mind":    "echomind",
}


class EntityNormalizer:
    """Upserts extracted entities; returns the database primary key."""

    # ----------------------------------------------------------
    # Public
    # ----------------------------------------------------------

    def upsert(self, entity: ExtractedEntity, last_seen: datetime) -> int:
        """
        Insert or update the entity row.
        Returns the entity's database ID.
        """
        canonical = self._resolve_alias(entity.normalized_name)
        entity.normalized_name = canonical  # mutate in place so callers see canonical

        with transaction() as cur:
            # Try to find existing entity
            cur.execute(
                """
                SELECT id, mention_count
                FROM   entities
                WHERE  normalized_name = %s
                  AND  entity_type     = %s
                """,
                (canonical, entity.entity_type),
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
                    (last_seen, entity_id),
                )
                log.debug(
                    f"Updated entity '{canonical}' ({entity.entity_type}) — id={entity_id}."
                )
            else:
                cur.execute(
                    """
                    INSERT INTO entities
                        (name, normalized_name, entity_type, mention_count, last_seen)
                    VALUES (%s, %s, %s, 1, %s)
                    RETURNING id
                    """,
                    (entity.name, canonical, entity.entity_type, last_seen),
                )
                entity_id = cur.fetchone()["id"]
                log.debug(
                    f"Inserted new entity '{canonical}' ({entity.entity_type}) — id={entity_id}."
                )

        return entity_id

    # ----------------------------------------------------------
    # Private
    # ----------------------------------------------------------

    @staticmethod
    def _resolve_alias(normalized: str) -> str:
        """Replace known aliases with their canonical form."""
        return _ALIAS_MAP.get(normalized, normalized)
