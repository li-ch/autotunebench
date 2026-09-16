-- Program DB schema (spec §6). The DB lives ONLY on the Mac (ar/pdb).
-- Application code may INSERT and transition status via store.transition();
-- there is deliberately no UPDATE/DELETE path for variants.

CREATE TABLE IF NOT EXISTS variants (
  id              TEXT PRIMARY KEY,        -- uuid7, time-ordered
  task_id         TEXT NOT NULL,
  parent_id       TEXT REFERENCES variants(id),   -- lineage edge
  island_id       INTEGER DEFAULT 0,       -- greedy strategy: always 0
  diff            TEXT NOT NULL,           -- unified diff
  semantic_delta  TEXT NOT NULL,           -- one sentence: what mechanism changed, which bottleneck (L4)
  metrics         TEXT NOT NULL,           -- JSON: BenchMeasurement.timing + correctness summary + flags
  hw_fingerprint  TEXT NOT NULL,           -- JSON: see C3 schema
  asi             TEXT,                    -- JSON: C4 output; null when asi=false
  score_bin       TEXT,                    -- C4 score(): <1.0|>=1.0|>=1.05|>=1.2|>=1.5
  status          TEXT NOT NULL CHECK(status IN
                    ('proposed','rejected','quarantined','committed')),
  gate_results    TEXT NOT NULL,           -- JSON: C6 GateResults (G1-G5 each status/detail/checked_at)
  cost_usd        REAL NOT NULL,
  gpu_seconds     REAL NOT NULL,
  llm_queries     INTEGER NOT NULL,
  created_at      TEXT NOT NULL            -- ISO-8601 UTC
);

CREATE TABLE IF NOT EXISTS islands (
  island_id INTEGER,
  task_id TEXT,
  last_migration_at TEXT,                  -- ring migration timestamp (evolution tier)
  PRIMARY KEY (island_id, task_id)
);

CREATE INDEX IF NOT EXISTS idx_variants_task_status ON variants(task_id, status);
CREATE INDEX IF NOT EXISTS idx_variants_parent ON variants(parent_id);
