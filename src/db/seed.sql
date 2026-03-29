-- ============================================================
-- EchoMind Phase 2 — Seed / Dummy Data
-- ============================================================

-- ─────────────────────────────────────────────────────────────
-- User preferences (default user = 1)
-- ─────────────────────────────────────────────────────────────
INSERT INTO user_preferences (user_id, salience_threshold)
VALUES (1, 0.6)
ON CONFLICT (user_id) DO NOTHING;

-- ─────────────────────────────────────────────────────────────
-- Tracked entities for user 1
-- ─────────────────────────────────────────────────────────────
INSERT INTO tracked_entities (user_id, normalized_name, entity_type, boost_value)
VALUES
    (1, 'echomind',    'project',  0.20),
    (1, 'abrar',       'person',   0.15),
    (1, 'amaan',       'person',   0.15),
    (1, 'abdullah',    'person',   0.15),
    (1, 'postgresql',  'tool',     0.10),
    (1, 'pgvector',    'tool',     0.10)
ON CONFLICT (user_id, normalized_name) DO NOTHING;

-- ─────────────────────────────────────────────────────────────
-- Dummy memory_chunks (Phase 1 output simulation)
-- ─────────────────────────────────────────────────────────────
INSERT INTO memory_chunks
    (user_id, session_id, timestamp, participants, content_type, raw_content, initial_salience, is_processed)
VALUES
    (
        1,
        'session-001',
        '2026-02-12 10:30:00+00',
        '["Abrar","Amaan"]',
        'message',
        'Amaan let''s finalize PostgreSQL for EchoMind architecture.',
        0.40,
        FALSE
    ),
    (
        1,
        'session-002',
        '2026-02-12 11:00:00+00',
        '["Amaan","Abdullah"]',
        'message',
        'We should discuss the EchoMind database design tomorrow.',
        0.35,
        FALSE
    ),
    (
        1,
        'session-003',
        '2026-02-12 11:45:00+00',
        '["Abrar","Abdullah"]',
        'message',
        'Abdullah suggested using pgvector for semantic search.',
        0.45,
        FALSE
    ),
    (
        1,
        'session-004',
        '2026-02-12 14:00:00+00',
        '["Abrar","Amaan","Abdullah"]',
        'transcript',
        'Meeting scheduled tomorrow to finalize the EchoMind API.',
        0.50,
        FALSE
    );
