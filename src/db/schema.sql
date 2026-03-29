-- ============================================================
-- EchoMind Phase 2 Schema
-- Layers 3 & 4: Semantic Understanding + Knowledge Structuring
-- ============================================================

-- ─────────────────────────────────────────────────────────────
-- PHASE 1 TABLE (already exists; reproduced here for reference)
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS memory_chunks (
    id                    SERIAL PRIMARY KEY,
    user_id               INTEGER NOT NULL DEFAULT 1,
    source_id             INTEGER,
    external_message_id   TEXT,
    session_id            TEXT,
    timestamp             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    participants          JSONB DEFAULT '[]',
    content_type          TEXT DEFAULT 'message',
    raw_content           TEXT NOT NULL,
    embedding             VECTOR(1536),          -- pgvector; nullable until Phase 1 fully wires it
    initial_salience      FLOAT DEFAULT 0.5,
    refined_salience      FLOAT,
    is_processed          BOOLEAN DEFAULT FALSE,
    metadata              JSONB DEFAULT '{}',
    created_at            TIMESTAMPTZ DEFAULT NOW()
);

-- ─────────────────────────────────────────────────────────────
-- ENTITIES
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS entities (
    id              SERIAL PRIMARY KEY,
    name            TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    entity_type     TEXT NOT NULL CHECK (entity_type IN (
                        'person','project','organization',
                        'tool','technology','topic','task'
                    )),
    mention_count   INTEGER DEFAULT 1,
    salience_score  FLOAT DEFAULT 0.5,
    last_seen       TIMESTAMPTZ,
    metadata        JSONB DEFAULT '{}',
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (normalized_name, entity_type)
);

-- ─────────────────────────────────────────────────────────────
-- TRACKED ENTITIES  (reference table – drives salience boosts)
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS tracked_entities (
    id              SERIAL PRIMARY KEY,
    user_id         INTEGER NOT NULL DEFAULT 1,
    normalized_name TEXT NOT NULL,
    entity_type     TEXT,
    boost_value     FLOAT DEFAULT 0.20,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (user_id, normalized_name)
);

-- ─────────────────────────────────────────────────────────────
-- USER PREFERENCES  (reference table – salience threshold etc.)
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS user_preferences (
    id                  SERIAL PRIMARY KEY,
    user_id             INTEGER NOT NULL UNIQUE DEFAULT 1,
    salience_threshold  FLOAT DEFAULT 0.6,
    metadata            JSONB DEFAULT '{}',
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

-- ─────────────────────────────────────────────────────────────
-- EVENTS
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS events (
    id              SERIAL PRIMARY KEY,
    user_id         INTEGER NOT NULL DEFAULT 1,
    title           TEXT NOT NULL,
    summary         TEXT,
    event_type      TEXT NOT NULL CHECK (event_type IN (
                        'decision','meeting','task',
                        'discussion','milestone','other'
                    )),
    start_time      TIMESTAMPTZ,
    salience_score  FLOAT,
    metadata        JSONB DEFAULT '{}',
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- ─────────────────────────────────────────────────────────────
-- ENTITY ↔ EVENT LINKS
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS entity_event_links (
    id          SERIAL PRIMARY KEY,
    entity_id   INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    event_id    INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    role        TEXT NOT NULL CHECK (role IN (
                    'participant','subject','organizer',
                    'mentioned','owner'
                )),
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (entity_id, event_id, role)
);

-- ─────────────────────────────────────────────────────────────
-- EVENT ↔ MEMORY LINKS  (traceability)
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS event_memory_links (
    id               SERIAL PRIMARY KEY,
    event_id         INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    memory_chunk_id  INTEGER NOT NULL REFERENCES memory_chunks(id) ON DELETE CASCADE,
    created_at       TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (event_id, memory_chunk_id)
);

-- ─────────────────────────────────────────────────────────────
-- PROCESSING QUEUE
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS processing_queue (
    id               SERIAL PRIMARY KEY,
    memory_chunk_id  INTEGER NOT NULL REFERENCES memory_chunks(id) ON DELETE CASCADE,
    status           TEXT NOT NULL DEFAULT 'pending'
                         CHECK (status IN ('pending','processing','done','retry','failed')),
    attempts         INTEGER DEFAULT 0,
    last_error       TEXT,
    created_at       TIMESTAMPTZ DEFAULT NOW(),
    updated_at       TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (memory_chunk_id)
);

-- ─────────────────────────────────────────────────────────────
-- INDEXES
-- ─────────────────────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_memory_chunks_unprocessed
    ON memory_chunks (is_processed, timestamp)
    WHERE is_processed = FALSE;

CREATE INDEX IF NOT EXISTS idx_entities_normalized
    ON entities (normalized_name, entity_type);

CREATE INDEX IF NOT EXISTS idx_entity_event_links_event
    ON entity_event_links (event_id);

CREATE INDEX IF NOT EXISTS idx_entity_event_links_entity
    ON entity_event_links (entity_id);

CREATE INDEX IF NOT EXISTS idx_event_memory_links_event
    ON event_memory_links (event_id);

CREATE INDEX IF NOT EXISTS idx_processing_queue_status
    ON processing_queue (status);
