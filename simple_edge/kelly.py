"""kelly.py — fractional Kelly position sizing for binary bets.

Conventions:
- `p` is your probability the bet resolves YES, in [0, 1].
- `price` is the market's implied YES probability, in (0, 1).
- A bet "on YES at price q" pays 1/q for every 1 staked if YES, else 0.
- `kelly_fraction` shrinks the stake (0.25 = quarter Kelly).
- `cap` caps the stake as a fraction of bankroll, regardless of edge.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Sizing:
    side: str           # "YES", "NO", or "PASS"
    stake: float        # currency amount
    fraction: float     # fraction of bankroll staked
    edge: float         # p - price  (signed; >0 favours YES)
    raw_kelly: float    # unfractioned Kelly fraction for the chosen side


def _kelly_binary(p: float, q: float) -> float:
    """Full-Kelly fraction for a binary bet at fair odds 1/q.

    f* = (b*p - (1-p)) / b   where b = (1-q)/q is net odds.
    Returns 0 if the edge is non-positive.
    """
    if not 0.0 < q < 1.0:
        raise ValueError(f"price must be in (0,1), got {q}")
    b = (1.0 - q) / q
    f = (b * p - (1.0 - p)) / b
    return max(0.0, f)


def size_bet(
    p: float,
    price: float,
    bankroll: float,
    *,
    kelly_fraction: float = 0.25,
    min_edge: float = 0.05,
    cap: float = 0.04,
) -> Sizing:
    """Return a position recommendation for a binary contract.

    - If |p - price| < min_edge: PASS.
    - Otherwise bet on the favoured side, sized at fractional Kelly, capped.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0,1], got {p}")
    if not 0.0 < price < 1.0:
        raise ValueError(f"price must be in (0,1), got {price}")
    if bankroll <= 0:
        raise ValueError(f"bankroll must be > 0, got {bankroll}")
    if not 0.0 < kelly_fraction <= 1.0:
        raise ValueError(f"kelly_fraction must be in (0,1], got {kelly_fraction}")

    edge = p - price
    if abs(edge) < min_edge:
        return Sizing(side="PASS", stake=0.0, fraction=0.0, edge=edge, raw_kelly=0.0)

    if edge > 0:
        side = "YES"
        raw = _kelly_binary(p, price)
    else:
        # betting NO at price (1-price) on YES => buying NO at q' = 1 - price
        side = "NO"
        raw = _kelly_binary(1.0 - p, 1.0 - price)

    frac = min(cap, kelly_fraction * raw)
    return Sizing(
        side=side,
        stake=frac * bankroll,
        fraction=frac,
        edge=edge,
        raw_kelly=raw,
    )


if __name__ == "__main__":
    import argparse, json

    ap = argparse.ArgumentParser(description="fractional Kelly sizing")
    ap.add_argument("p", type=float, help="your probability of YES")
    ap.add_argument("price", type=float, help="market price of YES")
    ap.add_argument("bankroll", type=float)
    ap.add_argument("--kelly", type=float, default=0.25)
    ap.add_argument("--min-edge", type=float, default=0.05)
    ap.add_argument("--cap", type=float, default=0.04)
    args = ap.parse_args()

    s = size_bet(
        args.p, args.price, args.bankroll,
        kelly_fraction=args.kelly, min_edge=args.min_edge, cap=args.cap,
    )
    print(json.dumps(s.__dict__, indent=2))
