# Black Entropy

**A calibrated forecasting stack with a cryptographically verifiable track record.**

Two packages with sharply asymmetric trust: `sable/` holds opinions (a Kalman-filter
belief engine that turns noisy signals into probabilistic forecasts), and
`calibration_engine/` holds truth (an append-only, hash-chained ledger that scores
every forecast against reality — Brier, calibration curves, closing-line value, and
an anytime-valid evidence ticker). An optional local-LLM agent (`sable_agent/`)
works the edges — research, market scouting, question drafting — with no write
access to anything: every output passes a human review gate, and every run is
audited on the same chain.

The design bet: in a market full of unaccountable predictions, *provable*
calibration is the product. Anyone — a customer, a skeptic, you — can recompute
the entire track record from the chain.

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py demo     # dashboard on a seeded demo DB → http://localhost:8100
python main.py all      # real pipeline: init → cycle → watch → report → verify
python main.py test     # full test suite
```

Everything runs offline with zero API keys (missing sources degrade to warnings).
Optional environment: `FRED_API_KEY` for live macro signals, a local
[Ollama](https://ollama.com) install with `qwen3:8b` for the agent
(`python main.py agent market_scout question="…" event_type=…`).
Copy `sable/config.example.json` to `sable/config.json` to change runtime
parameters — the real config is gitignored so keys never land in a commit.

## Documentation

| Doc | Contents |
|---|---|
| [TECH_STACK.md](TECH_STACK.md) | Full technical documentation: architecture, module map, the forecast lifecycle, scoring theory, the ledger spec, API, agent design |
| [KNOWNS.md](KNOWNS.md) | The risk register: known knowns/unknowns with code guards, and the integrity rules for published claims |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute without breaking the invariants |
| [docs/SEED_NOTES.md](docs/SEED_NOTES.md) | Original seed-stage design notes (historical) |

## Design invariants (the short version)

1. Forecasts are immutable once logged — cryptographically enforced.
2. The circuit breaker requires a human reset.
3. The forecaster never touches calibration data directly — ledgered writes in, feedback bus out.
4. Paper mode is the default; live anything is explicit opt-in.
5. The agent proposes; humans decide; the chain records both.

If a change would weaken any of these, it's not a refactor — it's a different product.
