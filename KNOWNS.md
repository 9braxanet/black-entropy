# Risk register — knowns and unknowns

`BE-03 · RISK REGISTER · DISTRIBUTION: PUBLIC — UNRESTRICTED`

Working risk register for the maritime OSINT credibility protocol. Every
entry either has a code guard (linked) or an explicit resolution plan.
Reviewed after each protocol phase.

---

## §1 Known knowns — settled, guarded in code

| Fact | Guard |
|---|---|
| Weekly forecasts on the same index are serially correlated; nominal n overstates evidence | `effective_sample_size()` in `scoring/metrics.py`; `credibility_report()` publishes `n_effective` next to `n` — always quote the adjusted number |
| Peeking at accumulating results invalidates fixed-N p-values | The e-value ticker (`scoring/sequential.py`) is anytime-valid by construction (Ville's inequality); no fixed-N claims anywhere in the protocol |
| The e-process is only valid if forecasts are committed before outcomes are knowable | Enforced by the append-only hash-chained ledger (`store/ledger.py`, format frozen in `docs/LEDGER_SPEC.md`); `main.py verify` recomputes every link |
| CLV is only meaningful when the market actually moved | `clv_stats()` excludes static markets from the win rate (`n_market_moved` reported separately) |
| One confidently-wrong forecast can crater a raw likelihood-ratio e-process | `hedge` parameter on `EValueTicker` — pre-register it, never change mid-stream |
| Thin markets (Manifold) produce noisy CLV | CLV reported per venue via `clv_pairs` view; weight or exclude thin venues in published claims |
| AIS spoofing is endemic in sanctioned/contested waters | Ablation anti-thesis (probe roadmap): publish forecast sensitivity to the AIS signal family |
| A single spoofed or corrupted observation can hijack a belief state | Pre-assimilation QC in `sable/belief/kalman.py`: innovation gating (soft 3σ inflate, hard 6σ reject) + Admiralty-graded trust weighting of observation noise; `qc_summary()` publishes reject rates |
| Test suites must never touch production data | Fixed 2026-07-10: `get_conn()` now resolves `DB_PATH` at call time so test fixtures isolate correctly |

## §2 Known unknowns — identified, unresolved

| Question | Why it matters | Resolution plan |
|---|---|---|
| Matched-market coverage: what % of maritime questions have a liquid market twin? | Determines CLV + self-audit sample size | Measure empirically in weeks 1–2 with the contract matcher; if <15%, CLV demotes from headline to supporting evidence |
| Resolution latency of "official source" ground truth for maritime binaries | Slow resolution reintroduces the 6-month problem | Prefer targets resolvable from data feeds (transit counts, rate indices) over targets needing news confirmation |
| GDELT signal-to-noise for maritime events specifically | Collector may need heavy filtering | Backtest replay (lever 4) measures this before live reliance |
| Does the Kalman/regime machinery transfer from macro to maritime signal families? | Core reuse assumption of the pivot | First 2 weeks of paper forecasts + backtest replay; fallback is simpler per-target models with the same scoring shell |

## §3 Unknown unknowns — structural defenses, not predictions

No list, by definition. The defenses are architectural:

- **Regime classifier + UNKNOWN_REGIME_GATE** — when the world state leaves
  historical support, position sizing and forecast confidence contract
  automatically rather than extrapolating.
- **Drift monitor (CUSUM)** — per-domain score decay triggers review before
  a broken model accumulates a long bad streak.
- **Adversarial probe** — every forecast carries its own strongest
  counter-argument; the probe's hit rate is itself tracked (meta-calibration).
- **Circuit breaker with human-only reset** — the audit book cannot dig
  itself deeper autonomously; a HALT is a published event, not a hidden one.
- **Signal-family diversity** — no forecast should survive the ablation of
  a single signal family (AIS, news, market prices) with unchanged
  confidence; if it does, the confidence was never real.

---

## §4 Standing integrity rules — binding on every published claim

1. Publish `n_effective`, never just `n`.
2. The evidence ticker's `anytime_p` is the only significance claim we make.
   Its hedge parameter is pre-registered (0.0) and never exposed as a knob.
3. CLV win rates always ship with `n_market_moved` and venue mix.
4. A HALT, a bad week, and a probe miss are ledger events like any other.
5. Two-source rule: an event's resolution source must be independent of the
   signals that produced its forecast. Where impossible, the question spec
   discloses it. Resolution criteria are written before the first forecast.
