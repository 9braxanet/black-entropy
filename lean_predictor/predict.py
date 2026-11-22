"""
lean_predictor/predict.py
========================
Distilled prediction model for small bets on Manifold Markets.
All of Black Entropy's core logic in one runnable file.

HOW IT WORKS
------------
A prediction model for markets whose price reflects *beliefs that can be
wrong* — prediction markets such as Manifold. It compares the market price
to an estimate that is INDEPENDENT of that price (a historical base rate,
or an external forecast such as Metaculus). When the two disagree by more
than MIN_EDGE, that's a research candidate. Fractional Kelly then sizes a
stake from the disagreement, capped at MAX_STAKE_PCT of bankroll.

The edge is only real when the independent estimate genuinely beats the
crowd. A base-rate-only candidate usually means the market knows something
the historical average doesn't — treat those as "go research this," not
"bet this." Calibrate on play money (Brier < ~0.18 over 20+ resolved bets)
before risking anything real.

Usage:
    python predict.py                  # show open bets + calibration
    python predict.py scan             # scan Manifold for research candidates
    python predict.py bet <id> <p>     # log a manual bet
    python predict.py resolve <id> <0|1>  # resolve outcome
    python predict.py calibration          # calibration summary report

Install:
    pip install requests scipy numpy
"""
import sys
import sqlite3
import time
import math
import requests
import numpy as np
from datetime import datetime, timezone
from scipy.stats import beta as beta_dist
from pathlib import Path

# ── Config ─────────────────────────────────────────────────────────────────────
DB_PATH         = Path("predictions.db")
MANIFOLD_BASE   = "https://api.manifold.markets/v0"
MIN_EDGE        = 0.06        # minimum |your_p - market_p| to bet
KELLY_FRACTION  = 0.25        # never change this until 200+ resolved bets
MAX_STAKE_PCT   = 0.03        # never more than 3% of bankroll per bet
BANKROLL        = 100.0       # starting bankroll in your currency
MIN_LIQUIDITY   = 100         # ignore thin markets below this
SEARCH_KEYWORDS = [
    "Fed rate", "inflation CPI", "recession 2025",
    "election", "GDP", "unemployment", "central bank"
]

# ── Base rates by event type ────────────────────────────────────────────────────
# From Metaculus historical data. These are your priors before any signal.
BASE_RATES = {
    "fed":        (0.18, 60),   # (rate, n) — Fed action vs consensus
    "election":   (0.50, 40),   # elections near 50/50 without info
    "economic":   (0.32, 200),  # economic indicator surprise
    "recession":  (0.15, 30),   # near-term recession
    "default":    (0.35, 30),   # anything else
}

# ── External forecasts (the only honest signal) ─────────────────────────────────
# To claim an edge you need an estimate INDEPENDENT of the market price.
# Map a Manifold market id → a Metaculus question id covering the same event;
# scan() will then compare the Manifold price against the Metaculus crowd
# forecast instead of falling back to the (weak) historical base rate.
#   EXTERNAL_FORECASTS = {"abc123": 12345}   # manifold_id -> metaculus_qid
EXTERNAL_FORECASTS: dict[str, int] = {}

# ── Database ────────────────────────────────────────────────────────────────────
def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS bets (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            contract_id TEXT NOT NULL,
            question    TEXT NOT NULL,
            your_p      REAL NOT NULL,
            market_p    REAL NOT NULL,
            edge        REAL NOT NULL,
            stake_pct   REAL NOT NULL,
            outcome     INTEGER,
            timestamp   TEXT NOT NULL
        );
    """)
    conn.commit()
    return conn

def log_bet(conn, contract_id, question, your_p, market_p):
    edge      = round(your_p - market_p, 4)
    stake_pct = kelly(your_p, market_p)
    conn.execute("""
        INSERT INTO bets (contract_id, question, your_p, market_p, edge, stake_pct, timestamp)
        VALUES (?,?,?,?,?,?,?)
    """, (contract_id, question, your_p, market_p, edge, stake_pct,
          datetime.now(timezone.utc).isoformat()))
    conn.commit()
    print(f"\n✓ Logged bet on: {question[:60]}")
    print(f"  Your p={your_p:.1%}  Market p={market_p:.1%}")
    print(f"  Edge={edge:+.1%}  Stake={stake_pct:.1%} of bankroll")
    print(f"  Stake amount={stake_pct * BANKROLL:.2f}")

def resolve_bet(conn, bet_id, outcome):
    conn.execute("UPDATE bets SET outcome=? WHERE id=?", (outcome, bet_id))
    conn.commit()
    print(f"✓ Resolved bet {bet_id} → {'YES' if outcome else 'NO'}")

# ── Core math ───────────────────────────────────────────────────────────────────
def kelly(your_p: float, market_p: float) -> float:
    """Fractional Kelly position size. Returns fraction of bankroll.

    Works for both directions: bet YES when your_p > market_p, NO when
    your_p < market_p. p/b are framed from the perspective of the side
    being bet so the Kelly formula stays standard.
    """
    if market_p <= 0 or market_p >= 1:
        return 0.0
    if your_p > market_p:          # bet YES
        b = (1 - market_p) / market_p
        p = your_p
    elif your_p < market_p:        # bet NO
        b = market_p / (1 - market_p)
        p = 1 - your_p
    else:                          # no edge
        return 0.0
    q     = 1 - p
    f     = (p * b - q) / max(b, 1e-6)
    stake = max(0.0, KELLY_FRACTION * f)
    return round(min(stake, MAX_STAKE_PCT), 4)

def estimate(base_rate: float, n: int, signal: float) -> tuple:
    """
    Bayesian probability estimate.
    base_rate: historical YES frequency
    n:         how many past events inform it
    signal:    strength of current evidence (-1 to +1)
               0 = neutral, +1 = strong YES signal, -1 = strong NO signal
    Returns: (p_estimate, ci_low, ci_high)
    """
    alpha = base_rate * n
    beta  = (1 - base_rate) * n
    lr    = math.exp(signal * 2.5)   # likelihood ratio from signal
    alpha_post = max(0.5, alpha * lr)
    dist  = beta_dist(alpha_post, beta)
    p     = float(np.clip(dist.mean(), 0.03, 0.97))
    lo    = float(np.clip(dist.ppf(0.05), 0.03, 0.97))
    hi    = float(np.clip(dist.ppf(0.95), 0.03, 0.97))
    return p, lo, hi

def metaculus_forecast(question_id: int) -> float | None:
    """Fetch Metaculus community forecast — free, no auth."""
    try:
        r = requests.get(
            f"https://www.metaculus.com/api2/questions/{question_id}/",
            timeout=8
        )
        d = r.json()
        cp = d.get("community_prediction", {})
        return cp.get("full", {}).get("q2")
    except Exception:
        return None

def independent_estimate(market_id: str, ctype: str) -> tuple:
    """Estimate a probability WITHOUT looking at the Manifold price.

    Order of preference:
      1. A mapped Metaculus community forecast (genuine external signal).
      2. The historical base rate for this event type (a weak prior).

    Returns (p_est, ci_low, ci_high, source). Deriving the estimate from the
    market price would be circular — any "edge" it produced would be an
    artifact of the formula, not real information — so we never do that.
    """
    qid = EXTERNAL_FORECASTS.get(market_id)
    if qid is not None:
        mp = metaculus_forecast(qid)
        if mp is not None:
            mp = float(np.clip(mp, 0.03, 0.97))
            return mp, mp, mp, "metaculus"
    base_r, base_n = BASE_RATES[ctype]
    p, lo, hi = estimate(base_r, base_n, signal=0.0)  # prior only, no signal
    return p, lo, hi, "base_rate"

# ── Calibration ─────────────────────────────────────────────────────────────────
def brier_score(conn) -> tuple:
    rows = conn.execute(
        "SELECT your_p, outcome FROM bets WHERE outcome IS NOT NULL"
    ).fetchall()
    if len(rows) < 5:
        return None, len(rows)
    p = np.array([r["your_p"] for r in rows])
    y = np.array([r["outcome"] for r in rows], dtype=float)
    return float(np.mean((p - y) ** 2)), len(rows)

def calibration_summary(conn):
    score, n = brier_score(conn)
    print(f"\n{'─'*50}")
    print("CALIBRATION SUMMARY")
    print(f"{'─'*50}")
    if score is None:
        print(f"  Resolved bets: {n} — need 5+ to compute Brier score")
        print("  Run on Manifold play money first")
    else:
        grade = "GREAT" if score < 0.15 else "GOOD" if score < 0.20 else "OK" if score < 0.25 else "STOP BETTING THIS DOMAIN"
        print(f"  Resolved bets:  {n}")
        print(f"  Brier score:    {score:.4f}  [{grade}]")
        print("  < 0.15 = excellent  |  < 0.20 = good  |  > 0.25 = no edge")

    open_bets = conn.execute(
        "SELECT * FROM bets WHERE outcome IS NULL ORDER BY timestamp DESC"
    ).fetchall()
    print(f"\nOPEN BETS ({len(open_bets)})")
    if open_bets:
        print(f"  {'ID':>4}  {'Edge':>6}  {'Stake':>5}  Question")
        for b in open_bets:
            print(f"  {b['id']:>4}  {b['edge']:>+.1%}  {b['stake_pct']:>4.1%}  {b['question'][:50]}")
    else:
        print("  None open")
    print(f"{'─'*50}\n")

# ── Market scanner ───────────────────────────────────────────────────────────────
def classify_keyword(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["fed", "fomc", "rate cut", "rate hike", "basis point"]):
        return "fed"
    if any(w in q for w in ["election", "vote", "president", "senate", "parliament"]):
        return "election"
    if any(w in q for w in ["cpi", "inflation", "gdp", "unemployment", "nfp", "pmi"]):
        return "economic"
    if any(w in q for w in ["recession", "downturn", "contraction"]):
        return "recession"
    return "default"

def scan_manifold():
    """Scan Manifold for markets with potential edge."""
    print("\nScanning Manifold Markets...")
    found = []

    for keyword in SEARCH_KEYWORDS:
        try:
            r = requests.get(
                f"{MANIFOLD_BASE}/search-markets",
                params={"term": keyword, "limit": 10, "filter": "open", "sort": "liquidity"},
                timeout=10
            )
            r.raise_for_status()
            markets = r.json()
            for m in markets:
                if m.get("outcomeType") != "BINARY":
                    continue
                # Manifold's search payload may omit liquidity fields; only
                # filter when a value is actually present, otherwise we'd
                # silently drop every market (missing -> 0 -> always < min).
                liq = m.get("totalLiquidity")
                if liq is None:
                    liq = m.get("pool", {}).get("YES")  # fallback estimate
                if liq is not None and liq < MIN_LIQUIDITY:
                    continue
                p_market = float(m.get("probability", 0.5))
                q        = m.get("question", "")
                ctype    = classify_keyword(q)
                # Estimate independently of the market price (see docstring).
                p_est, lo, hi, source = independent_estimate(m["id"], ctype)
                edge = p_est - p_market
                if abs(edge) > MIN_EDGE:
                    found.append({
                        "id":       m["id"],
                        "question": q,
                        "p_market": p_market,
                        "p_est":    p_est,
                        "ci_lo":    lo,
                        "ci_hi":    hi,
                        "edge":     edge,
                        "stake":    kelly(p_est, p_market),
                        "type":     ctype,
                        "source":   source,
                        "liq":      liq if liq is not None else 0,
                    })
            time.sleep(0.3)
        except Exception as e:
            print(f"  Warning: {e}")

    if not found:
        print("No edges found above threshold. Try adjusting MIN_EDGE or keywords.")
        return

    found.sort(key=lambda x: abs(x["edge"]), reverse=True)
    n_ext = sum(1 for m in found if m["source"] == "metaculus")
    print(f"\nFound {len(found)} research candidates "
          f"({n_ext} backed by an external forecast, "
          f"{len(found) - n_ext} by base rate only):\n")
    for i, m in enumerate(found[:10], 1):
        direction = "YES" if m["edge"] > 0 else "NO"
        flag = "" if m["source"] == "metaculus" else "  ⚠ base-rate prior only — verify before betting"
        print(f"{i:>2}. [{m['type']:>9}] {m['question'][:58]}")
        print(f"     Market: {m['p_market']:.1%}  Estimate: {m['p_est']:.1%} "
              f"[{m['ci_lo']:.1%}-{m['ci_hi']:.1%}]  via {m['source']}")
        print(f"     Edge: {m['edge']:+.1%}  → lean {direction}  Stake: {m['stake']:.1%}  Liq: ${m['liq']:.0f}{flag}")
        print(f"     ID: {m['id']}")
        print()

    print("These are starting points for research, not signals to bet blindly.")
    print("A base-rate-only candidate just means the market differs from history —")
    print("often the market is right and knows something the base rate doesn't.")
    print("\nTo log a bet once you've formed your own view:")
    print("  python predict.py bet <contract_id> <your_probability>")
    print("  Example: python predict.py bet will-fed-cut-2025 0.28")

# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    conn = init_db()
    args = sys.argv[1:]

    if not args:
        calibration_summary(conn)
        print("Commands:")
        print("  python predict.py scan                     — find edges on Manifold")
        print("  python predict.py bet <id> <your_p>       — log a bet")
        print("  python predict.py resolve <bet_id> <0|1>  — record outcome")
        print("  python predict.py calibration              — calibration summary")
        return

    cmd = args[0].lower()

    if cmd == "scan":
        scan_manifold()

    elif cmd == "bet" and len(args) >= 3:
        contract_id = args[1]
        your_p      = float(args[2])
        if not (0.0 < your_p < 1.0):
            print(f"your_p must be a probability strictly between 0 and 1 "
                  f"(got {your_p}). Aborting.")
            return
        # Fetch current market price
        try:
            r = requests.get(f"{MANIFOLD_BASE}/market/{contract_id}", timeout=8)
            r.raise_for_status()
            d        = r.json()
            market_p = float(d["probability"])
            question = d.get("question", contract_id)
        except Exception:
            market_p = float(input("Can't fetch market price. Enter it manually: "))
            question = contract_id

        edge = your_p - market_p
        if abs(edge) < MIN_EDGE:
            print(f"Edge {edge:+.1%} is below minimum {MIN_EDGE:.0%}. Not logging.")
            return
        log_bet(conn, contract_id, question, your_p, market_p)

    elif cmd == "resolve" and len(args) >= 3:
        bet_id  = int(args[1])
        outcome = int(args[2])
        resolve_bet(conn, bet_id, outcome)
        calibration_summary(conn)

    elif cmd == "calibration":
        calibration_summary(conn)

    else:
        print(f"Unknown command: {cmd}")
        print("Usage: python predict.py [scan | bet <id> <p> | resolve <id> <0|1> | calibration]")

if __name__ == "__main__":
    main()
