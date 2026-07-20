-- ──────────────────────────────────────────────────────────────────────────
-- chat-memory — PostgreSQL + pgvector schema
-- Run on the server after `CREATE EXTENSION` privileges are available.
-- Authoritative schema; Alembic migrations should reproduce this.
-- ──────────────────────────────────────────────────────────────────────────

CREATE EXTENSION IF NOT EXISTS vector;     -- pgvector: vector type + HNSW/IVFFlat indexes
CREATE EXTENSION IF NOT EXISTS pg_trgm;    -- trigram similarity for fuzzy keyword matching

-- ──────────────────────────────────────────────────────────────────────────
-- Long-term memories
-- ──────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS memories (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id           TEXT NOT NULL,
    session_id        TEXT,                                   -- origin session (nullable)

    -- classification
    type              TEXT NOT NULL
                      CHECK (type IN ('user_profile','preference','project','workflow')),
    tier              TEXT NOT NULL DEFAULT 'long_term'
                      CHECK (tier IN ('long_term','episodic')),
    category          TEXT,                                   -- fine-grained subtype
    content           TEXT NOT NULL,                          -- canonical, self-contained statement
    content_vector    vector(1024),                           -- ── DIM MUST EQUAL EMBEDDING_DIM (.env) and the model ──
    structured_data   JSONB NOT NULL DEFAULT '{}'::jsonb,     -- per-type fields (see CLAUDE.md §4.2)
    keywords          TEXT[] NOT NULL DEFAULT '{}',           -- for keyword search + filtering

    -- provenance
    source            TEXT NOT NULL
                      CHECK (source IN ('auto_extracted','user_explicit','system_inferred')),

    -- extraction quality dimensions (0.0–1.0 unless noted)
    importance        DOUBLE PRECISION NOT NULL DEFAULT 0.5 CHECK (importance BETWEEN 0 AND 1),
    confidence        DOUBLE PRECISION NOT NULL DEFAULT 0.5 CHECK (confidence BETWEEN 0 AND 1),
    stability         DOUBLE PRECISION NOT NULL DEFAULT 0.5 CHECK (stability BETWEEN 0 AND 1),
    reuse_value       DOUBLE PRECISION NOT NULL DEFAULT 0.5 CHECK (reuse_value BETWEEN 0 AND 1),
    sensitivity       TEXT NOT NULL DEFAULT 'non_sensitive',  -- non_sensitive|personal|sensitive|restricted

    -- lifecycle / linking
    status            TEXT NOT NULL DEFAULT 'active',          -- active|superseded|archived
    version           INT NOT NULL DEFAULT 1,
    supersedes        UUID REFERENCES memories(id),

    -- access stats (feed recency/frequency scoring)
    access_count      INT NOT NULL DEFAULT 0,
    last_accessed_at  TIMESTAMPTZ,

    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    event_time        TIMESTAMPTZ,                             -- when an episodic event happened
    expires_at        TIMESTAMPTZ                              -- optional TTL; episodic memories decay
);

-- Full-text column for keyword search: blends content (weight A) and keywords (weight B).
-- NOTE: a GENERATED column can't hold this (to_tsvector-based exprs aren't IMMUTABLE), so we
-- maintain `tsv` with a BEFORE INSERT/UPDATE trigger instead.
-- 'simple' config is whitespace-tokenized; for Chinese, pre-tokenize with jieba in Python and
-- store tokens in `keywords` (blended here), or install `zhparser`. See CLAUDE.md §6.1.
ALTER TABLE memories ADD COLUMN IF NOT EXISTS tsv tsvector;

CREATE OR REPLACE FUNCTION memories_tsv_trigger() RETURNS trigger AS $$
BEGIN
    NEW.tsv :=
        setweight(to_tsvector('simple', coalesce(NEW.content, '')), 'A') ||
        setweight(to_tsvector('simple', coalesce(array_to_string(NEW.keywords, ' '), '')), 'B');
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_memories_tsv ON memories;
CREATE TRIGGER trg_memories_tsv BEFORE INSERT OR UPDATE ON memories
    FOR EACH ROW EXECUTE FUNCTION memories_tsv_trigger();

-- Indexes
CREATE INDEX IF NOT EXISTS idx_mem_user        ON memories(user_id);
CREATE INDEX IF NOT EXISTS idx_mem_user_type   ON memories(user_id, type);
CREATE INDEX IF NOT EXISTS idx_mem_user_status ON memories(user_id, status);
CREATE INDEX IF NOT EXISTS idx_mem_user_tier   ON memories(user_id, tier, status);
CREATE INDEX IF NOT EXISTS idx_mem_vec         ON memories USING hnsw (content_vector vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_mem_tsv         ON memories USING gin(tsv);
CREATE INDEX IF NOT EXISTS idx_mem_keywords    ON memories USING gin(keywords);
CREATE INDEX IF NOT EXISTS idx_mem_trgm        ON memories USING gin (content gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_mem_expires     ON memories(expires_at) WHERE expires_at IS NOT NULL;

-- updated_at auto-bump
CREATE OR REPLACE FUNCTION bump_updated_at() RETURNS TRIGGER AS $$
BEGIN NEW.updated_at = now(); RETURN NEW; END;
$$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS trg_memories_updated ON memories;
CREATE TRIGGER trg_memories_updated BEFORE UPDATE ON memories
    FOR EACH ROW EXECUTE FUNCTION bump_updated_at();

-- ──────────────────────────────────────────────────────────────────────────
-- Sessions / short-term memory
-- ──────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS sessions (
    id              TEXT PRIMARY KEY,                       -- session_id
    user_id         TEXT NOT NULL,
    summary         TEXT,                                   -- rolling compressed summary of older messages
    messages        JSONB NOT NULL DEFAULT '[]'::jsonb,     -- recent raw messages (the window)
    token_count     INT NOT NULL DEFAULT 0,
    message_count   INT NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
DROP TRIGGER IF EXISTS trg_sessions_updated ON sessions;
CREATE TRIGGER trg_sessions_updated BEFORE UPDATE ON sessions
    FOR EACH ROW EXECUTE FUNCTION bump_updated_at();
