"""tracker.py — log predictions, resolve outcomes, compute Brier score.

Minimal JSONL-backed prediction tracker. No external deps.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, asdict
from typing import Iterable, Optional

DEFAULT_DB = os.path.join(os.path.dirname(__file__), "data", "predictions.jsonl")


@dataclass
class Prediction:
    id: str
    question: str
    p: float                  # forecast probability of YES, in [0, 1]
    created_at: float         # unix ts when logged
    resolved: Optional[bool] = None  # True=YES, False=NO, None=open
    resolved_at: Optional[float] = None
    notes: str = ""


def _ensure_db(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        open(path, "a").close()


def _load(path: str) -> list[Prediction]:
    _ensure_db(path)
    out: list[Prediction] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(Prediction(**json.loads(line)))
    return out


def _save_all(path: str, rows: Iterable[Prediction]) -> None:
    _ensure_db(path)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(asdict(r)) + "\n")


def log_prediction(question: str, p: float, notes: str = "", db: str = DEFAULT_DB) -> Prediction:
    """Append a new prediction. Predictions are immutable once logged."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"probability must be in [0,1], got {p}")
    pred = Prediction(
        id=uuid.uuid4().hex[:12],
        question=question,
        p=float(p),
        created_at=time.time(),
        notes=notes,
    )
    _ensure_db(db)
    with open(db, "a") as f:
        f.write(json.dumps(asdict(pred)) + "\n")
    return pred


def resolve(pred_id: str, outcome: bool, db: str = DEFAULT_DB) -> Prediction:
    """Resolve an open prediction. Errors if already resolved or unknown id."""
    rows = _load(db)
    target = None
    for r in rows:
        if r.id == pred_id:
            target = r
            break
    if target is None:
        raise KeyError(f"unknown prediction id: {pred_id}")
    if target.resolved is not None:
        raise ValueError(f"prediction {pred_id} already resolved")
    target.resolved = bool(outcome)
    target.resolved_at = time.time()
    _save_all(db, rows)
    return target


def brier_score(db: str = DEFAULT_DB) -> dict:
    """Mean Brier score over all resolved predictions.

    Brier = mean((p - y)^2), lower is better. 0.25 = always guessing 50/50.
    """
    rows = [r for r in _load(db) if r.resolved is not None]
    if not rows:
        return {"n": 0, "brier": None, "base_rate": None}
    sq = [(r.p - (1.0 if r.resolved else 0.0)) ** 2 for r in rows]
    base = sum(1 for r in rows if r.resolved) / len(rows)
    return {
        "n": len(rows),
        "brier": sum(sq) / len(sq),
        "base_rate": base,
    }


def list_open(db: str = DEFAULT_DB) -> list[Prediction]:
    return [r for r in _load(db) if r.resolved is None]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="prediction tracker")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_log = sub.add_parser("log", help="log a new prediction")
    p_log.add_argument("question")
    p_log.add_argument("p", type=float)
    p_log.add_argument("--notes", default="")

    p_res = sub.add_parser("resolve", help="resolve a prediction")
    p_res.add_argument("id")
    p_res.add_argument("outcome", choices=["yes", "no"])

    sub.add_parser("score", help="print Brier score")
    sub.add_parser("open", help="list open predictions")

    args = ap.parse_args()
    if args.cmd == "log":
        pr = log_prediction(args.question, args.p, args.notes)
        print(f"logged {pr.id}: p={pr.p:.3f}  {pr.question!r}")
    elif args.cmd == "resolve":
        pr = resolve(args.id, args.outcome == "yes")
        print(f"resolved {pr.id} -> {'YES' if pr.resolved else 'NO'}")
    elif args.cmd == "score":
        print(json.dumps(brier_score(), indent=2))
    elif args.cmd == "open":
        for r in list_open():
            print(f"{r.id}  p={r.p:.3f}  {r.question}")
