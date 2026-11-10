# Contributing

Thanks for looking at Black Entropy. It's a small codebase with strong opinions —
the opinions are the product, so please read this before your first PR.

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py test        # everything should pass before you touch anything
```

The suite is fast (~4s) and deterministic: agent tests run on a scripted
`FakeBackend`, DB tests on isolated temp databases. No network, no model,
no API keys needed to develop.

## The rules that aren't style preferences

These come from [KNOWNS.md](KNOWNS.md) and the invariants in
[README.md](README.md). PRs that violate them will be declined regardless
of code quality:

- **Never weaken the ledger.** No UPDATE/DELETE paths on chained tables, no
  write that bypasses `insert_prediction`/`append_event`, no "convenience"
  flag that skips hashing.
- **The agent gets no write tools.** Mission outputs go through `gates.py`
  review queues. If your feature needs the agent to write something, it
  needs a gate and a human decision, not a new tool.
- **Statistical honesty is load-bearing.** Effective sample size ships next
  to raw n; the evidence ticker's hedge is pre-registered; new metrics must
  be proper scoring rules or clearly labelled otherwise.
- **Observation QC is not optional.** New signal sources register in
  `SOURCE_GRADES` with an Admiralty grade and provide a provenance hash.
- **Safety constants are not config.** Kelly fraction ceiling, drawdown
  trip, probe history minimum: changing these requires a design discussion,
  not a PR that edits a number.

## Code conventions

Match the local style: section dividers (`# ── name ───`), aligned
assignments in dataclasses/dicts, dataclasses over dicts at module
boundaries, pure functions in `scoring/`, lazy imports only to break real
cycles. Every behavior change ships with a test in the matching `tests/`
directory; tests must be isolated (use the `conn` fixture / `tmp_path`,
never the real data directory — there's history here).

## Good first contributions

- New signal collectors (`sable/signals/`) — follow the FRED pattern:
  normalise to [0,1], attach provenance, register a grade.
- New venue fetchers (`calibration_engine/ingest/market_poller.py`).
- Agent missions (`sable_agent/missions.py`) — objective, schema, gate.
- Dashboard panels (`calibration_engine/api/static/index.html`).

Open an issue before large changes; the architecture docs in
[TECH_STACK.md](TECH_STACK.md) explain why things are shaped as they are.
