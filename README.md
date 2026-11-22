# Black Entropy

**Software that makes probability forecasts about real-world events — and keeps
tamper-proof, publicly checkable score of how right or wrong it turned out to be.**

## What is this?

Anyone can claim they predicted something. Almost nobody can *prove* their
prediction record: forecasts get quietly revised, misses get forgotten, and
"we called it" is marketing, not evidence.

Black Entropy is a forecasting system built so that cheating on your own track
record is impossible:

1. **It forecasts.** The system ingests public data (economic indicators, news,
   market prices), maintains a statistical model of the world, and produces
   probability forecasts for concrete yes/no questions — e.g. *"Will the Suez
   Canal be closed to shipping at any point this month? → 12%."*
2. **It commits.** Every forecast is written to an append-only ledger where each
   entry is cryptographically chained to the previous one (like a tiny private
   blockchain, minus the coins). Once logged, a forecast cannot be edited,
   deleted, or backdated without breaking the chain — and anyone can re-verify
   the chain with one command.
3. **It gets scored.** When the real-world outcome is known, it's appended to
   the same chain, and the system grades itself with standard forecasting
   metrics: was "70%" actually right about 70% of the time? Did the forecasts
   beat the prediction markets? The results — good or embarrassing — go on a
   live dashboard.

The end product is a **verifiable track record**: a claim like "our 70% means
70%" that a skeptic can check mathematically instead of taking on faith.

There's also an optional AI research assistant (a local LLM via
[Ollama](https://ollama.com)) that hunts for news sources, drafts questions, and
proposes outcome resolutions — but it has zero write access: everything it
produces goes to a human review queue, and every run it makes is logged on the
same chain it can't touch.

## Who is this for?

- **Forecasting / prediction-market people** — a complete, tested reference
  implementation of calibration scoring (Brier, calibration curves, closing-line
  value, anytime-valid e-values) wired to an immutable commit log.
- **Researchers & students** — working examples of Kalman belief states, Platt
  recalibration, proper scoring rules, and sequential (peek-safe) hypothesis
  testing, each with its own test suite.
- **Builders of accountable AI/analyst systems** — a pattern for letting an LLM
  agent do real research while a cryptographic audit trail and human gates keep
  it honest.

The current target domain is maritime & supply-chain disruption (chokepoint
closures, port strikes, shipping risk), but the machinery is domain-agnostic —
event types are just labels.

## Quickstart

Requires Python 3.11+. No API keys needed; everything runs offline.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py demo     # dashboard with simulated history → http://localhost:8100
python main.py all      # real pipeline: init → forecast cycle → score → verify chain
python main.py test     # 159-test suite (~4s)
```

No Python? Docker works too — this builds the image and opens the same demo
dashboard on http://localhost:8100:

```bash
docker build -t black-entropy . && docker run --rm -p 8100:8100 black-entropy
```

`main.py demo` is the fastest way to *see* it: a dark-mode dashboard showing
calibration curves, the evidence ticker ("1 in N odds this accuracy is luck"),
and the live hash chain — on a seeded demo database, fully isolated from real data.

![Black Entropy dashboard — score cards, evidence ticker, reliability diagram, per-domain breakdown, CLV, and the live verified ledger feed](docs/dashboard.png)

Optional extras: `FRED_API_KEY` for live macro signals, `ollama pull qwen3:8b`
for the agent (`python main.py agent market_scout question="…" event_type=…`),
and the commented packages in `requirements.txt`. Copy
`sable/config.example.json` → `sable/config.json` to tune runtime parameters.

## How it's put together

Two packages with deliberately asymmetric trust. `sable/` is **the forecaster**:
signal collectors feed a Kalman-filter world model (with source-trust grading
and outlier rejection, so one spoofed data point can't hijack the belief state),
a regime classifier and Bayesian prediction head turn beliefs into
probabilities, and a Kelly-criterion decision engine (paper-mode by default,
with a human-reset circuit breaker) sizes hypothetical positions. `calibration_engine/`
is **the referee**: the hash-chained ledger, the scoring rules, the
recalibration feedback loop, and the dashboard/API. The forecaster can only
*append* forecasts and *read* feedback — it can never touch its own scores.

Full detail, module by module: **[TECH_STACK.md](TECH_STACK.md)**.

| More docs | |
|---|---|
| [docs/LEDGER_SPEC.md](docs/LEDGER_SPEC.md) | Frozen hash-chain format + test vectors, for independent verifiers |
| [KNOWNS.md](KNOWNS.md) | Risk register + the integrity rules for published claims |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute without breaking the invariants |
| [docs/SEED_NOTES.md](docs/SEED_NOTES.md) | Original seed-stage design notes (historical) |

## Design invariants (the short version)

1. Forecasts are immutable once logged — cryptographically enforced.
2. The circuit breaker requires a human reset.
3. The forecaster never touches calibration data directly — ledgered writes in, feedback bus out.
4. Paper mode is the default; live anything is explicit opt-in.
5. The agent proposes; humans decide; the chain records both.

If a change would weaken any of these, it's not a refactor — it's a different
product. License: [Apache-2.0](LICENSE).
