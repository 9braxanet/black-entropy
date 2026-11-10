"""
sable_agent/gates.py
The ONLY writers in the agent system. A gate takes a schema-validated
WorkProduct and routes it: review queues (human confirms before anything
touches truth) — never a direct DB/ledger write from mission output.

Queues are append-only JSONL under calibration_engine/data/queues/.
Humans drain them via `python main.py review`.
"""
from __future__ import annotations
import json
from dataclasses import asdict
from pathlib import Path

QUEUE_DIR = Path(__file__).parent.parent / "calibration_engine" / "data" / "queues"

GATE_FILES = {
    "resolutions_queue": "resolutions.jsonl",
    "matches_queue":     "matches.jsonl",
    "questions_queue":   "questions.jsonl",
}


def route(work_product) -> Path:
    """Append a completed WorkProduct to its mission's review queue."""
    gate = work_product.gate
    if gate not in GATE_FILES:
        raise ValueError(f"unknown gate '{gate}'")
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    path = QUEUE_DIR / GATE_FILES[gate]
    with open(path, "a") as f:
        f.write(json.dumps(asdict(work_product)) + "\n")
    return path


def pending(gate: str) -> list[dict]:
    """Unreviewed items in a queue (reviewed items carry review.decision)."""
    path = QUEUE_DIR / GATE_FILES[gate]
    if not path.exists():
        return []
    items = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    decided = {
        i["review"]["run_id"] for i in items
        if i.get("review") and i["review"].get("run_id")
    }
    return [i for i in items if i.get("run_id") not in decided and not i.get("review")]


def record_decision(gate: str, run_id: str, decision: str, reviewer_note: str = "") -> None:
    """Append a review decision as its own queue line (queues stay append-only)."""
    path = QUEUE_DIR / GATE_FILES[gate]
    with open(path, "a") as f:
        f.write(json.dumps({
            "review": {"run_id": run_id, "decision": decision, "note": reviewer_note},
        }) + "\n")
