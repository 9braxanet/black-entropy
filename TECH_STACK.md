# System reference

`BE-01 · SYSTEM REFERENCE · DISTRIBUTION: PUBLIC — UNRESTRICTED`

> **TL;DR** — Black Entropy is a calibrated forecasting stack with a cryptographically
> verifiable track record. `sable/` holds opinions (belief engine → forecasts → position
> sizing). `calibration_engine/` holds truth (immutable ledger → scoring → recalibration).
> They touch only through two one-way channels. Everything a buyer or investor might
> doubt is independently checkable.

**Status**: seed / pre-beta · **Vertical**: maritime & supply-chain disruption ·
**Tests**: 191 passing · **Python**: 3.11+ · **License**: Apache-2.0

---

## Contents

1. [System overview](#1-system-overview)
2. [Quickstart](#2-quickstart)
3. [Repository map](#3-repository-map)
4. [The forecast lifecycle](#4-the-forecast-lifecycle)
5. [Scoring & the credibility protocol](#5-scoring--the-credibility-protocol)
6. [Trust & QC layer](#6-trust--qc-layer)
7. [The ledger](#7-the-ledger)
8. [HTTP API](#8-http-api)
9. [Dashboard](#9-dashboard)
10. [SABLE agent](#10-sable-agent-sable_agent)
11. [Configuration](#11-configuration)
12. [Testing](#12-testing)
13. [Operations](#13-operations)
14. [Design invariants](#14-design-invariants)

---

## 1. System overview

```
main.py ──────────────── one entry point, seventeen commands
   │
   ▼
sable/                    "the forecaster" — strategic belief engine
   signals → belief → regime → prediction → probe → decision
   │
   │  forecasts (ledgered write — the ONLY write path)
   ▼
calibration_engine/       "the referee" — ground truth & scoring
   store+ledger → scoring → analysis → feedback → api
   │
   └──▶ feedback bus (jsonl) ──▶ back into sable/prediction
```

**Design philosophy.** The forecaster and the referee are separate packages with
sharply asymmetric trust: SABLE may be wrong, the calibration engine may not be
gamed. SABLE writes forecasts through the engine's own ledgered write path and
receives learning only via a JSONL feedback bus. Neither imports the other's
internals. You can replace the entire belief engine without touching the track
record — and prove to an outsider that you didn't touch it.

## 2. Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py demo     # dashboard on a seeded demo DB → localhost:8100
python main.py all      # real pipeline: init → cycle → watch → report → verify
```

| Command | What it does |
|---|---|
| `python main.py init` | create DB + schema, verify ledger |
| `python main.py cycle` | one SABLE forecast cycle (paper mode) |
| `python main.py watch` | resolution + CLV-snapshot pass |
| `python main.py report` | full credibility report (JSON) |
| `python main.py verify` | recompute every ledger hash link (exit 1 on tamper) |
| `python main.py test` | run all 191 tests |
| `python main.py serve` | API + dashboard on `:8100` |
| `python main.py demo` | same, on an isolated seeded demo DB |
| `python main.py scheduler` | autonomous mode — all jobs on cron |
| `python main.py agent` | one agent mission (`agent <mission> key=value …`) |
| `python main.py review` | triage the agent's human-review queues |
| `python main.py status` | one-screen operational health check (read-only) |
| `python main.py backup` | online DB snapshot, chain-verified on the copy |
| `python main.py anchor` | record the chain head in `ANCHORS.md` + OTS stamp + Ed25519 signature |
| `python main.py anchor upgrade` | upgrade pending OpenTimestamps receipts to Bitcoin attestations |
| `python main.py anchor verify` | re-check every anchor row's signature + receipt status |
| `python main.py commit '<json>'` | commitment hash + salt for a private forecast |
| `python main.py reveal '<json>' <salt> <hash>` | check a published commitment |
| `python main.py all` | init → cycle → watch → report → verify |

Optional environment: `FRED_API_KEY` (macro signals), `KALSHI_API_KEY`
(venue polling), `BLACK_ENTROPY_DB` (point the stack at any DB file —
demo/staging isolation).

## 3. Repository map

| Path | Role | Key exports |
|---|---|---|
| `main.py` | single entry point | all commands |
| `sable/signals/collectors.py` | signal fetchers + provenance envelope | `Signal`, `SOURCE_GRADES`, `provenance_hash` |
| `sable/signals/correlation_scanner.py` | cross-asset correlation breaks (dims 25–29) | `CorrelationScanner` |
| `sable/belief/kalman.py` | 50-dim Kalman world state + observation QC | `WorldState`, `KalmanBeliefUpdater`, `ADMIRALTY_TRUST` |
| `sable/regime/classifier.py` | 4-component GMM regime posterior | `RegimeClassifier` |
| `sable/base_rates/` | three-tier base-rate lookup + Metaculus history | `BaseRateRetriever` |
| `sable/prediction/head.py` | prior × likelihood → calibrated forecast | `PredictionHead`, `Forecast` |
| `sable/probe/adversarial.py` | Popperian anti-thesis per forecast | `AdversarialProbe` |
| `sable/probe/drift_monitor.py` | per-domain edge decay (CUSUM-style) | `DriftMonitor` |
| `sable/decision/engine.py` | fractional Kelly + circuit breaker | `DecisionEngine`, `CircuitBreaker` |
| `sable/run.py` | the daily cycle orchestrator | `run_cycle` |
| `calibration_engine/store/schema.sql` | tables, views, append-only triggers | — |
| `calibration_engine/store/db.py` | CRUD; every write also appends to the ledger | `get_conn`, `insert_prediction`, `resolved_arrays` |
| `calibration_engine/store/ledger.py` | hash chain, verification, commit-reveal | `append_event`, `verify_chain`, `commitment` |
| `calibration_engine/scoring/metrics.py` | all proper scoring rules | `brier_score`, `weighted_interval_score`, `clv_stats`, `effective_sample_size` |
| `calibration_engine/scoring/sequential.py` | anytime-valid evidence ticker | `EValueTicker`, `TickerBook` |
| `calibration_engine/analysis/credibility.py` | the one-call skeptical-buyer report | `credibility_report` |
| `calibration_engine/ingest/` | pollers, CLV snapshots, scheduler | `ResolutionWatcher`, `SnapshotWatcher` |
| `calibration_engine/feedback/recalibrator.py` | Platt scaling + domain weights + bus | `fit_platt`, `FeedbackBus` |
| `calibration_engine/api/server.py` | FastAPI + static dashboard | `app` |
| `sable_agent/` | mission-based LLM agent: runtime, read-only tools, gates, missions | `AgentRuntime`, `MISSIONS`, `OllamaBackend` |
| `sim_agent_impact.py` | protocol simulation (full-stack + Monte Carlo) | — |
| `simple_edge/`, `lean_predictor/` | standalone stdlib mini-stacks (sandboxes) | — |

## 4. The forecast lifecycle

1. **Collect** — collectors return `Signal`s normalised to `[0,1]`
   (0.5 = neutral), each carrying source, Admiralty grade, fetch time,
   and a SHA256 of the raw upstream payload.
2. **Assimilate** — the Kalman updater applies trust-weighted noise and
   innovation gating (§6) before letting any observation move the
   50-dim world state. QC verdicts are tallied and logged.
3. **Classify** — the GMM emits a regime posterior (mass aggregated per
   label; `UNKNOWN` below threshold gates position size downstream).
4. **Predict** — base rate (own history → Metaculus → fallback priors)
   updated on the odds at constant prior strength by a world-state
   likelihood ratio; Platt recalibration and domain weights from the
   feedback bus applied last.
5. **Probe** — the adversarial probe scores the anti-thesis; low
   conviction shrinks the forecast toward it and recomputes the edge.
6. **Decide** — fractional Kelly (0.25) with hard caps; circuit breaker
   halts on 8% drawdown and only a human can reset it.
7. **Commit** — the forecast is written once, immutably, and a
   `FORECAST` event joins the hash chain in the same transaction.
8. **Resolve & score** — watchers record outcomes (+ closing price) as
   `RESOLUTION` events; scoring, recalibration, and the evidence ticker
   all derive from this immutable history.

## 5. Scoring & the credibility protocol

| Metric | Function | What it proves |
|---|---|---|
| Brier / log score | `brier_score`, `log_score` | headline accuracy |
| ECE + reliability diagram | `expected_calibration_error` | "our 70% means 70%" |
| Murphy decomposition | `murphy_decompose` | discrimination vs calibration (resolution is what buyers pay for) |
| WIS / pinball | `weighted_interval_score` | continuous targets — high resolution velocity |
| **CLV** | `clv_stats` | the market moves *toward* us — skill signal with no resolution wait |
| **Effective sample size** | `effective_sample_size` | serial-correlation-honest n (always published beside raw n) |
| **Evidence ticker** | `EValueTicker` | anytime-valid proof: `anytime_p` is valid at every peek (Ville's inequality) — a live, un-p-hackable significance ticker |

The e-ticker is a likelihood-ratio e-process against the market benchmark.
Its validity requires forecasts committed before outcomes are knowable —
which the ledger enforces by construction. The `hedge` parameter is
pre-registered (0.0) and never exposed as an API knob.

**Key thresholds** (see `KNOWNS.md` for the full risk register):

| Parameter | Value | Where |
|---|---|---|
| MIN_EDGE / MAX_STAKE_PCT / KELLY_FRACTION | 0.05 / 0.04 / 0.25 | `decision/engine.py`, overridable via `config.json` |
| Circuit breaker | 8% drawdown, human reset | `CircuitBreaker` |
| Probe activation | 200 resolved predictions | `AdversarialProbe.MIN_HISTORY` |
| Evidence threshold | odds ≥ 20× (p ≤ 0.05) | dashboard + reports |

## 6. Trust & QC layer

Every observation is a fallible sensor — AIS transponder, news feed, or
(eventually) an LLM. The same machinery grades them all:

- **Admiralty trust** — source grade A–F maps to a trust multiplier;
  observation noise becomes `R / (trust × confidence)`. A grade-F source
  carries 20× the noise of grade A: verification is a variance, not a wall.
- **Innovation gating** — normalised innovation σ against the prior:
  σ ≤ 3 accept · 3–6 inflate noise by (σ/3)² · > 6 reject outright.
  A single spoofed ping cannot hijack the belief state; `qc_summary()`
  publishes reject rates.
- **Provenance envelope** — every `Signal` records who, when, and a hash
  of exactly what was seen, byte-compatible with ledger canonicalisation.

## 7. The ledger

Append-only, hash-chained event log (`GENESIS | FORECAST | RESOLUTION |
AUDIT | NOTE`):

```
row_hash = SHA256(prev_hash + "\n" + event_type + "\n" + t_appended + "\n" + canonical_json(payload))
```

The byte-exact format (with test vectors for independent verifiers) is
frozen in [`docs/LEDGER_SPEC.md`](docs/LEDGER_SPEC.md).

- SQLite triggers block UPDATE/DELETE; `verify_chain()` recomputes every
  link and detects edits even if an attacker drops the triggers (tested).
- **Anchoring**: publish the head hash externally (git commit cadence +
  OpenTimestamps) — backdating then requires forging third-party history.
  `main.py anchor` records the verified head in `ANCHORS.md` (and as a
  `NOTE` event), OTS-stamps it (`anchors/<first16>.ots`, when the optional
  `opentimestamps-client` is installed — `anchor upgrade` promotes pending
  receipts to Bitcoin attestations), and Ed25519-signs it with the
  operator's SSH key (`anchors/<first16>.sig`, checked against
  `anchors/allowed_signers`; the chain gives integrity, the signature adds
  authorship). The signed/stamped bytes are exactly
  `black-entropy-anchor-v1\n<t>\n<length>\n<head>\n`; `anchor verify`
  re-checks every recorded row. Committing `ANCHORS.md` and `anchors/`
  completes the anchor.
- **Commit-then-reveal**: `commitment(payload, salt)` lets paid forecasts
  stay private while remaining publicly verifiable after resolution.
- Binary *and* quantile forecasts are chain-backed; agent runs log as
  `AUDIT` events (hash-pointer to full transcripts).

## 8. HTTP API

`uvicorn calibration_engine.api.server:app` (or `main.py serve`) on `:8100`.

| Endpoint | Purpose |
|---|---|
| `POST /forecast` · `POST /resolve` | ingestion (write path — gated, see below) |
| `GET /metrics` · `/reliability` · `/domains` · `/drift` | scoring surfaces |
| `GET /credibility` | the full skeptical-buyer report in one call |
| `GET /ledger/head` · `/ledger/verify` · `/ledger/events` | the "check us" endpoints |
| `POST /recalibrate/{domain}` | Platt refit + feedback-bus emit |
| `GET /docs` | interactive OpenAPI explorer |

Write endpoints (`/forecast`, `/resolve`, `/recalibrate/{domain}`) pass
through a shared guard: `BLACK_ENTROPY_API_TOKEN` requires
`Authorization: Bearer <token>` on every write, and
`BLACK_ENTROPY_READONLY=1` rejects all writes — the mode for a public
deploy, where the track record is readable but only the operator's
pipeline (hitting the DB directly) can add to it. Read endpoints are
never gated. Both unset → open, for local development.

## 9. Dashboard

Single-file dark-theme monitor (`api/static/index.html`, vanilla JS +
Chart.js, no build step) served at `/`. Shows: score cards, evidence
ticker with "1 in X that the edge is luck", CLV per snapshot label,
reliability diagram, Murphy bar, domain breakdown, drift monitor, chain
verification badge, and a live ledger event feed. `main.py demo` serves
it on a seeded, fully isolated demo DB.

## 10. SABLE agent (`sable_agent/`)

A mission-based local-LLM agent — *a junior analyst with no keys to the
building*. Runs on Ollama (default `qwen3:8b`, pinned by weights digest;
`FakeBackend` keeps tests deterministic and model-free). Read-only tools
only (`search_web` via the GDELT news archive, `fetch_url` with content
hashing, `search_markets`, canned calibration reads, AST-safe `compute`);
ALL writes go through harness-owned gates — human review queues drained by
`main.py review`. Citations must hash-match pages fetched in the same run,
with a distinct-domain minimum for resolution research; budgets and a
`HALT` file bound every run; every run — success or failure — lands as an
`AUDIT` ledger event carrying the model fingerprint and transcript hash.
Missions v1: `resolve_research`, `market_scout`, `question_draft`.
Roadmap: `red_team`, `panel_forecast` (the agent as a scored forecaster
on the panel).

## 11. Configuration

| Surface | Keys |
|---|---|
| `sable/config.json` | `bankroll`, `min_edge`, `max_stake_pct`, `kelly_fraction`, `paper_mode`, API keys |
| Environment | `FRED_API_KEY`, `KALSHI_API_KEY`, `BLACK_ENTROPY_DB`, `BLACK_ENTROPY_HOST`, `BLACK_ENTROPY_API_TOKEN`, `BLACK_ENTROPY_READONLY`, `BLACK_ENTROPY_WEBHOOK`, `BLACK_ENTROPY_SIGNING_KEY` (path to an Ed25519 SSH key, kept outside the repo), `BLACK_ENTROPY_SIGNING_ID` (allowed_signers principal, default `black-entropy-operator`) |
| Class constants (safety rails, not config) | Kelly ceiling, drawdown trip, probe history, QC gates |

Paper mode is the default; live mode is explicit opt-in (invariant #4).

## 12. Testing

```bash
python main.py test        # 191 tests, ~4s
```

Highlights beyond unit coverage: a 300-simulation Ville false-positive
check (the ticker's error control holds empirically), a ledger tamper
test that drops the triggers and edits history (verification must catch
it), QC spoof-rejection tests, and full-lifecycle chain-integrity tests.
`sim_agent_impact.py` runs the whole protocol end-to-end plus Monte
Carlo scenario comparison.

## 13. Operations

`main.py scheduler` runs everything autonomously:

| Job | Cadence |
|---|---|
| Resolution watcher | every 30 min |
| Contract refresh | hourly |
| CLV price snapshots | hourly |
| SABLE cycle | daily 06:00 UTC |
| Domain recalibration | daily 08:00 UTC (per-domain fault isolation) |
| Full contract re-seed | Mondays 07:00 UTC |

Operational rules: nightly DB backup (`main.py backup` — online snapshot,
chain-verified on the copy); anchor the chain head on every public git
push (`main.py anchor` — stamps and signs when `ots` / a signing key are
configured; run `main.py anchor upgrade` on a later pass so OTS receipts
don't sit pending forever, and `main.py anchor verify` to audit the whole
anchor log); a circuit-breaker HALT is a published ledger
event, never a quiet reset — and, with `BLACK_ENTROPY_WEBHOOK` set, also
a push notification (as are new resolutions); the daily 1-hour human
review (resolutions + queues, `main.py status` first) is the system's
true operating tempo.

## 14. Design invariants

1. Every forecast is immutable once logged — now cryptographically enforced.
2. The circuit breaker requires a human reset — no automatic recovery.
3. SABLE never modifies calibration data directly — ledgered write path in,
   feedback bus out.
4. Paper mode is default — live is explicit opt-in.
5. Kelly stays at 0.25 until 500+ resolutions with ECE < 0.05.
6. Published claims follow the integrity rules in `KNOWNS.md`
   (ESS beside n, pre-registered hedge, CLV with venue mix, failures are
   ledger events, two-source resolution).

---

**Document index**: BE-00 [`README.md`](README.md) — program overview ·
BE-02 [`docs/LEDGER_SPEC.md`](docs/LEDGER_SPEC.md) — frozen hash-chain format ·
BE-03 [`KNOWNS.md`](KNOWNS.md) — risk register & integrity rules ·
BE-04 [`CONTRIBUTING.md`](CONTRIBUTING.md) — engagement protocol ·
BE-05 [`docs/SEED_NOTES.md`](docs/SEED_NOTES.md) — archive, original seed-stage notes.
