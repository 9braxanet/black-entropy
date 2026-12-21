# Archive — Calibration Engine + SABLE seed notes

`BE-05 · ARCHIVE · STATUS: HISTORICAL · DISTRIBUTION: PUBLIC — UNRESTRICTED`

> **Historical document.** This is the original seed-stage plan, kept for
> provenance. Module layout, commands, and thresholds have since evolved —
> for current instructions see [README.md](../README.md) and
> [TECH_STACK.md](../TECH_STACK.md).

---

## Repository layout

```
black_entropy/
├── calibration_engine/          # scores, stores, and recalibrates forecasts
│   ├── store/
│   │   ├── schema.sql           # predictions table + views
│   │   └── db.py                # connection pool + CRUD
│   ├── scoring/
│   │   └── metrics.py           # brier, ECE, log score, Murphy decomposition
│   ├── analysis/
│   │   └── analyzer.py          # domain breakdown, edge drift detection
│   ├── feedback/
│   │   └── recalibrator.py      # Platt scaling + domain weights + feedback bus
│   ├── ingest/
│   │   └── market_poller.py     # Manifold + Kalshi API pollers + resolution watcher
│   ├── api/
│   │   └── server.py            # FastAPI server — /metrics, /reliability, /domains
│   └── tests/
│       └── test_scoring.py
│
├── sable/                       # Strategic Autonomous Belief and Learning Engine
│   ├── belief/
│   │   └── kalman.py            # Kalman filter world state + signal dimension map
│   ├── signals/
│   │   └── collectors.py        # FRED macro + options flow + NLP news embedder
│   ├── regime/
│   │   └── classifier.py        # 4-state GMM regime classifier
│   ├── prediction/
│   │   └── head.py              # base rate retrieval + Bayesian update + Platt
│   ├── decision/
│   │   └── engine.py            # Kelly sizing + circuit breaker + decision output
│   ├── probe/
│   │   └── adversarial.py       # Popperian self-falsification probe
│   ├── run.py                   # main run loop orchestrator
│   ├── config.json              # runtime parameters
│   └── tests/
│       └── test_sable_core.py
│
└── requirements.txt
```

---

## Steps to begin — Calibration Engine

### Step 1 — Environment
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2 — Initialise database
```bash
python -c "from calibration_engine.store.db import get_conn; get_conn()"
# Creates calibration_engine/data/calibration.db with schema applied
```

### Step 3 — Verify scoring
```bash
pytest calibration_engine/tests/ -v
# All scoring tests should pass in < 5 seconds
# Key checks: brier=0 for perfect forecaster, ECE near-zero for calibrated data
```

### Step 4 — Start API server
```bash
uvicorn calibration_engine.api.server:app --reload --port 8100
# Visit http://localhost:8100/docs for interactive API explorer
```

### Step 5 — Log first forecast manually
```bash
curl -X POST http://localhost:8100/forecast \
  -H "Content-Type: application/json" \
  -d '{"contract_id":"manifold_test_1","venue":"manifold","event_type":"fed_rate_decision","p_sable":0.38,"p_market":0.35}'
```

### Step 6 — Wire resolution watcher
```python
from calibration_engine.ingest.market_poller import ResolutionWatcher
from calibration_engine.store.db import get_conn
conn = get_conn()
watcher = ResolutionWatcher(conn)   # no Kalshi key needed for Manifold
# Run watcher.watch() every 30 minutes via APScheduler
```

### Step 7 — Run for 2 weeks on Manifold play money
- Create 20+ forecasts per week across all event types
- Use GET /reliability to plot your first calibration curve
- Target ECE < 0.08 before enabling Platt scaling

### Step 8 — Enable Platt recalibration (after 20+ resolutions per domain)
```bash
curl -X POST http://localhost:8100/recalibrate/fed_rate_decision
# Emits feedback event to data/feedback_bus.jsonl
# SABLE reads this on next cycle startup
```

---

## Steps to begin — SABLE

### Step 1 — FRED API key
Register free at https://fred.stlouisfed.org/docs/api/api_key.html
```bash
export FRED_API_KEY="your_key_here"
```

### Step 2 — Verify Kalman filter
```bash
pytest sable/tests/test_sable_core.py::TestKalmanFilter -v
# Verify uncertainty decreases with repeated observations
```

### Step 3 — Test signal collection
```python
from sable.signals.collectors import collect_macro_signals
signals = collect_macro_signals()   # fetches 10 FRED series
for s in signals:
    print(f"{s.name}: raw={s.raw_value:.2f} norm={s.norm_value:.3f}")
```

### Step 4 — Run one full cycle in paper mode
```python
# Ensure paper_mode=true in sable/config.json
python -m sable.run
# Outputs JSON decisions — no live trades
```

### Step 5 — Train regime classifier (after 30 days of data)
```python
# Once you have ~30 daily world state snapshots in data/world_states/
from sable.regime.classifier import RegimeClassifier
import numpy as np
X = np.load("sable/data/world_state_history.npy")   # (n_days, 50)
clf = RegimeClassifier()
clf.fit(X)
# Saves model to sable/data/gmm_params.json
# Manually review: label each component by examining its centroid features
```

### Step 6 — Run daily cron job
```bash
# crontab -e
0 6 * * 1-5 cd /path/to/black_entropy && .venv/bin/python -m sable.run >> logs/sable.log 2>&1
```

### Step 7 — Do NOT activate adversarial probe until 200 resolved predictions
The probe requires a populated calibration history to generate meaningful anti-theses.
It activates automatically once the DB count exceeds MIN_HISTORY=200.

### Step 8 — First live capital deployment (after calibration track record)
- Set `paper_mode: false` in config.json
- Set `bankroll` to actual deployment capital (start small: CHF 1,000)
- Set `min_edge: 0.06` and `max_stake_pct: 0.02` — more conservative than defaults
- Monitor circuit_state.json daily; any HALT requires manual review before reset

---

## Key thresholds at seed stage

| Parameter            | Seed value | Notes                              |
|----------------------|------------|------------------------------------|
| MIN_EDGE             | 0.05       | raise to 0.06 for first live run   |
| MAX_STAKE_PCT        | 0.04       | never exceed; lower is safer       |
| KELLY_FRACTION       | 0.25       | fractional Kelly — do not increase |
| CIRCUIT_BREAKER      | 8%         | drawdown before halt               |
| MIN_CONFIDENCE       | 0.40       | raise as track record builds       |
| UNKNOWN_REGIME_GATE  | active     | auto-reduces position in unknowns  |
| PROBE_MIN_HISTORY    | 200        | resolutions before probe activates |

---

## Design invariants — never violate these

1. Every forecast is immutable once logged to the calibration DB
2. The circuit breaker requires a human reset — no automatic recovery
3. SABLE never modifies calibration engine data directly — feedback bus only
4. Paper mode is default — live mode requires explicit opt-in
5. Kelly fraction stays at 0.25 until 500+ resolved predictions with ECE < 0.05
