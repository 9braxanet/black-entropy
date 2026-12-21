<div align="center">

# BLACK ENTROPY

**Calibrated forecasting stack · cryptographically verifiable track record**

`BE-00 · PROGRAM OVERVIEW · DISTRIBUTION: PUBLIC — UNRESTRICTED`

[![tests](https://github.com/9braxanet/black-entropy/actions/workflows/ci.yml/badge.svg)](https://github.com/9braxanet/black-entropy/actions/workflows/ci.yml)

*The system forecasts. The ledger remembers. Anyone can check.*

</div>

---

## 00 · Mandate

Anyone can claim they predicted something. Almost nobody can **prove** their
prediction record: forecasts get quietly revised, misses get forgotten, and
"we called it" is marketing, not evidence.

Black Entropy is a forecasting system engineered so that cheating on its own
track record is impossible — for outsiders, and for its operators:

1. **It forecasts.** The system ingests public data (economic indicators,
   news, market prices), maintains a statistical model of the world, and
   issues probability forecasts for concrete yes/no questions — e.g. *"Will
   the Suez Canal be closed to shipping at any point this month? → 12%."*
2. **It commits.** Every forecast is written to an append-only ledger in
   which each entry is cryptographically chained to the previous one (a
   tiny private blockchain, minus the coins). Once logged, a forecast cannot
   be edited, deleted, or backdated without breaking the chain — and anyone
   can re-verify the chain with one command.
3. **It is scored.** When the real-world outcome is known, it is appended to
   the same chain, and the system grades itself with standard forecasting
   metrics: was "70%" actually right about 70% of the time? Did the
   forecasts beat the prediction markets? The results — flattering or not —
   go to a live dashboard.

The deliverable is a **verifiable track record**: a claim like "our 70%
means 70%" that a skeptic checks mathematically instead of taking on faith.

An optional AI research assistant (a local LLM via
[Ollama](https://ollama.com)) hunts for news sources, drafts questions, and
proposes outcome resolutions. It holds **zero write authority**: everything
it produces lands in a human review queue, and every run it makes is logged
on the same chain it cannot touch.

## 01 · Intended operators

- **Forecasting / prediction-market people** — a complete, tested reference
  implementation of calibration scoring (Brier, calibration curves,
  closing-line value, anytime-valid e-values) wired to an immutable commit
  log.
- **Researchers & students** — working examples of Kalman belief states,
  Platt recalibration, proper scoring rules, and sequential (peek-safe)
  hypothesis testing, each with its own test suite.
- **Builders of accountable AI/analyst systems** — a pattern for letting an
  LLM agent do real research while a cryptographic audit trail and human
  gates keep it honest.

Current target domain: maritime & supply-chain disruption (chokepoint
closures, port strikes, shipping risk). The machinery is domain-agnostic —
event types are just labels.

## 02 · Deployment

Requires Python 3.11+. No API keys needed; everything runs offline.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py demo     # dashboard with simulated history → http://localhost:8100
python main.py all      # real pipeline: init → forecast cycle → score → verify chain
python main.py test     # 172-test suite (~4s)
```

No Python? The container route builds the same stack and serves the same
demo dashboard on http://localhost:8100:

```bash
docker build -t black-entropy . && docker run --rm -p 8100:8100 black-entropy
```

`main.py demo` is the fastest way to *see* it: a dark-mode command view
showing calibration curves, the evidence ticker ("1 in N odds this accuracy
is luck"), and the live hash chain — on a seeded demo database, fully
isolated from real data.

![Black Entropy dashboard — score cards, evidence ticker, reliability diagram, per-domain breakdown, CLV, and the live verified ledger feed](docs/dashboard.png)

Optional extras: `FRED_API_KEY` for live macro signals, `ollama pull qwen3:8b`
for the agent (`python main.py agent market_scout question="…" event_type=…`),
and the commented packages in `requirements.txt`. Copy
`sable/config.example.json` → `sable/config.json` to tune runtime parameters.

## 03 · Architecture

Two packages with deliberately asymmetric trust. `sable/` is **the
forecaster**: signal collectors feed a Kalman-filter world model (with
source-trust grading and outlier rejection, so one spoofed data point cannot
hijack the belief state), a regime classifier and Bayesian prediction head
turn beliefs into probabilities, and a Kelly-criterion decision engine
(paper-mode by default, with a human-reset circuit breaker) sizes
hypothetical positions. `calibration_engine/` is **the referee**: the
hash-chained ledger, the scoring rules, the recalibration feedback loop, and
the dashboard/API. The forecaster can only *append* forecasts and *read*
feedback — it can never touch its own scores.

Full detail, module by module: **[TECH_STACK.md](TECH_STACK.md)**.

### Document index

| ID | Document | Contents |
|---|---|---|
| BE-01 | [TECH_STACK.md](TECH_STACK.md) | System reference — every module, metric, and threshold |
| BE-02 | [docs/LEDGER_SPEC.md](docs/LEDGER_SPEC.md) | Frozen hash-chain format + test vectors, for independent verifiers |
| BE-03 | [KNOWNS.md](KNOWNS.md) | Risk register + the integrity rules binding published claims |
| BE-04 | [CONTRIBUTING.md](CONTRIBUTING.md) | Engagement protocol — how to contribute without breaking the invariants |
| BE-05 | [docs/SEED_NOTES.md](docs/SEED_NOTES.md) | Archive — original seed-stage design notes (historical) |
| BE-06 | [ANCHORS.md](ANCHORS.md) | Anchor log — chain heads lodged in public git history |
| BE-07 | [SECURITY.md](SECURITY.md) | Security policy — scope, reporting, cryptographic upgrade path |

## 04 · Invariants

1. Forecasts are immutable once logged — cryptographically enforced.
2. The circuit breaker requires a human reset.
3. The forecaster never touches calibration data directly — ledgered writes
   in, feedback bus out.
4. Paper mode is the default; live anything is explicit opt-in.
5. The agent proposes; humans decide; the chain records both.

A change that weakens any of these is not a refactor — it is a different
product. License: [Apache-2.0](LICENSE).
