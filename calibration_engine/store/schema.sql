-- ============================================================
-- Black Entropy — Calibration Engine
-- Prediction log schema
-- ============================================================

CREATE TABLE IF NOT EXISTS predictions (
    id              TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
    contract_id     TEXT NOT NULL,
    venue           TEXT NOT NULL,          -- 'manifold' | 'kalshi' | 'polymarket'
    event_type      TEXT NOT NULL,          -- taxonomy label
    p_sable         REAL NOT NULL,          -- SABLE forecast [0,1]
    ci_lo           REAL,                   -- 90% credible interval low
    ci_hi           REAL,                   -- 90% credible interval high
    p_market        REAL,                   -- market price at forecast time
    p_market_close  REAL,                   -- market price at resolution
    outcome         INTEGER,                -- 0 | 1 | NULL (unresolved)
    t_forecast      TEXT NOT NULL,          -- ISO8601
    t_resolution    TEXT,                   -- ISO8601 | NULL
    regime          TEXT,                   -- regime label at forecast time
    world_state_vec TEXT,                   -- JSON array: 50-dim vector snapshot
    metadata        TEXT DEFAULT '{}'       -- JSON blob: any extra context
);

CREATE INDEX IF NOT EXISTS idx_event_type   ON predictions(event_type);
CREATE INDEX IF NOT EXISTS idx_venue        ON predictions(venue);
CREATE INDEX IF NOT EXISTS idx_t_forecast   ON predictions(t_forecast);
CREATE INDEX IF NOT EXISTS idx_outcome      ON predictions(outcome);

-- Resolved view — only use resolved contracts for scoring
CREATE VIEW IF NOT EXISTS resolved AS
    SELECT * FROM predictions
    WHERE outcome IS NOT NULL;

-- Calibration bins view — 10 equal-width bins
CREATE VIEW IF NOT EXISTS calibration_bins AS
    SELECT
        ROUND(CAST(CAST(p_sable * 10 AS INTEGER) AS REAL) / 10, 1) AS bin,
        AVG(p_sable)   AS mean_predicted,
        AVG(outcome)   AS freq_actual,
        COUNT(*)       AS n
    FROM resolved
    GROUP BY bin
    ORDER BY bin;

-- ============================================================
-- Credibility protocol — CLV snapshots + continuous targets
-- ============================================================

-- Market price snapshots after forecast time (T+48h, T+7d).
-- Resolution-free skill signal: did the market move toward us?
CREATE TABLE IF NOT EXISTS price_snapshots (
    id            TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
    prediction_id TEXT NOT NULL REFERENCES predictions(id),
    label         TEXT NOT NULL,          -- 't+48h' | 't+7d'
    p_market      REAL NOT NULL,
    t_snapshot    TEXT NOT NULL,          -- ISO8601
    UNIQUE (prediction_id, label)
);

CREATE INDEX IF NOT EXISTS idx_snap_pred ON price_snapshots(prediction_id);

-- Quantile forecasts on continuous targets (WIS-scored, forecast-hub style).
-- High resolution velocity: weekly targets → 8x the scoring cadence of
-- long-horizon binaries.
CREATE TABLE IF NOT EXISTS quantile_forecasts (
    id           TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
    target_id    TEXT NOT NULL,           -- e.g. 'ais.hormuz.transits_weekly'
    quantiles    TEXT NOT NULL,           -- JSON {"0.05": v, "0.25": v, "0.5": v, ...}
    horizon_days INTEGER NOT NULL,
    t_forecast   TEXT NOT NULL,           -- ISO8601
    t_target     TEXT NOT NULL,           -- date the target value refers to
    observed     REAL,                    -- filled at resolution
    t_resolution TEXT,
    wis          REAL,                    -- weighted interval score at resolution
    metadata     TEXT DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_qf_target   ON quantile_forecasts(target_id);
CREATE INDEX IF NOT EXISTS idx_qf_resolved ON quantile_forecasts(observed);

-- CLV pairs: forecast-time price joined to each later snapshot.
CREATE VIEW IF NOT EXISTS clv_pairs AS
    SELECT
        p.id            AS prediction_id,
        p.event_type    AS event_type,
        p.venue         AS venue,
        p.p_sable       AS p_sable,
        p.p_market      AS p_market_open,
        s.label         AS label,
        s.p_market      AS p_market_later
    FROM predictions p
    JOIN price_snapshots s ON s.prediction_id = p.id
    WHERE p.p_market IS NOT NULL;

-- ============================================================
-- Append-only hash-chained ledger
-- Validity precondition for the evidence ticker: forecasts are
-- provably committed before outcomes are knowable.
-- ============================================================

CREATE TABLE IF NOT EXISTS ledger (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL CHECK (event_type IN
                   ('GENESIS','FORECAST','RESOLUTION','AUDIT','NOTE')),
    payload    TEXT NOT NULL,          -- canonical JSON
    t_appended TEXT NOT NULL,          -- ISO8601, covered by the hash
    prev_hash  TEXT NOT NULL,
    row_hash   TEXT NOT NULL UNIQUE
);

CREATE TRIGGER IF NOT EXISTS ledger_no_update
    BEFORE UPDATE ON ledger
    BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;

CREATE TRIGGER IF NOT EXISTS ledger_no_delete
    BEFORE DELETE ON ledger
    BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;

-- ============================================================
-- Signal archive — raw training data for future house models
-- Not part of the track-record chain (the ledger covers claims;
-- this preserves inputs so ANY future feature representation can
-- be re-derived from history, not just today's 50-dim state).
-- ============================================================

CREATE TABLE IF NOT EXISTS signal_archive (
    id           TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
    cycle_ts     TEXT NOT NULL,          -- groups one cycle's snapshot
    name         TEXT NOT NULL,
    raw_value    REAL,
    norm_value   REAL NOT NULL,
    confidence   REAL,
    source       TEXT,
    source_grade TEXT,
    payload_hash TEXT,                   -- provenance: hash of raw upstream payload
    qc_action    TEXT                    -- ACCEPT | INFLATE | REJECT | DROPPED
);

CREATE INDEX IF NOT EXISTS idx_sig_cycle ON signal_archive(cycle_ts);
CREATE INDEX IF NOT EXISTS idx_sig_name  ON signal_archive(name);
