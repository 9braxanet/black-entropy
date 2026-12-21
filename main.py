#!/usr/bin/env python
"""
main.py — Black Entropy single entry point.

Run everything from here:

    python main.py init        # create fresh DB + schema, verify ledger
    python main.py cycle       # one SABLE forecast cycle (paper mode)
    python main.py watch       # one resolution + CLV-snapshot pass
    python main.py report      # full credibility report (JSON)
    python main.py verify      # recompute every ledger hash link
    python main.py test        # run the whole test suite
    python main.py serve       # API server + dashboard on :8100 (blocking)
    python main.py demo        # dashboard on a seeded demo DB (blocking)
    python main.py scheduler   # autonomous scheduler (blocking)
    python main.py agent <m>   # run one agent mission (resolve_research | market_scout | question_draft)
    python main.py review      # drain agent review queues (human gate)
    python main.py status      # one-screen operational health check (read-only)
    python main.py backup      # online DB snapshot, chain-verified
    python main.py anchor      # record the chain head in ANCHORS.md (external anchoring)
    python main.py commit '<json>'                # commitment hash + salt for a private forecast
    python main.py reveal '<json>' <salt> <hash>  # check a published commitment
    python main.py all         # init → cycle → watch → report → verify

`all` is the daily driver: one command runs a full pass and prints the
state of the track record. Everything is offline-safe — missing API keys
degrade to warnings, never a crash.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))


def cmd_init() -> int:
    from calibration_engine.store.db import get_conn, DB_PATH
    from calibration_engine.store.ledger import verify_chain
    conn = get_conn()
    v = verify_chain(conn)
    conn.close()
    print(f"DB ready: {DB_PATH}")
    print(f"Ledger:   ok={v['ok']} length={v['length']} head={v['head'][:16]}…")
    return 0


def cmd_cycle() -> int:
    from sable.run import load_config, run_cycle
    decisions = run_cycle(load_config())
    print(json.dumps(decisions, indent=2))
    return 0


def cmd_watch() -> int:
    import os
    from calibration_engine.store.db import get_conn
    from calibration_engine.ingest.market_poller import ResolutionWatcher
    from calibration_engine.ingest.price_snapshots import SnapshotWatcher
    conn = get_conn()
    try:
        kalshi   = os.getenv("KALSHI_API_KEY")
        resolved = ResolutionWatcher(conn, kalshi).watch()
        snapped  = SnapshotWatcher(conn, kalshi).snapshot()
    finally:
        conn.close()
    print(f"resolved: {len(resolved)}  snapshots: {len(snapped)}")
    return 0


def cmd_report() -> int:
    from calibration_engine.store.db import get_conn
    from calibration_engine.analysis.credibility import credibility_report
    conn = get_conn()
    try:
        print(json.dumps(credibility_report(conn), indent=2))
    finally:
        conn.close()
    return 0


def cmd_verify() -> int:
    from calibration_engine.store.db import get_conn
    from calibration_engine.store.ledger import verify_chain
    conn = get_conn()
    try:
        v = verify_chain(conn)
    finally:
        conn.close()
    print(json.dumps(v, indent=2))
    return 0 if v["ok"] else 1


def cmd_test() -> int:
    import pytest
    return pytest.main(["calibration_engine/tests/", "sable/tests/",
                        "sable_agent/tests/", "-q"])


def cmd_serve() -> int:
    import os
    import uvicorn
    # Default binds loopback only; containers set BLACK_ENTROPY_HOST=0.0.0.0.
    host = os.environ.get("BLACK_ENTROPY_HOST", "127.0.0.1")
    uvicorn.run("calibration_engine.api.server:app", host=host, port=8100)
    return 0


def cmd_demo() -> int:
    """Seed a simulated 8-week history into a SEPARATE demo DB and serve
    the dashboard on it. The real track record is never touched."""
    import os
    from sim_agent_impact import run_scenario, SCENARIOS
    data_dir = ROOT / "calibration_engine" / "data"
    demo_db  = data_dir / "demo.db"
    if not demo_db.exists():
        print("Seeding demo DB — 8 simulated weeks at agent tempo…")
        result = run_scenario("demo", SCENARIOS["with_agent"], data_dir)
        print(f"  {result['resolved_in_window']} resolutions, "
              f"{result['ledger_events']} ledger events, chain ok={result['chain_ok']}")
    os.environ["BLACK_ENTROPY_DB"] = str(demo_db)
    print(f"Demo DB:   {demo_db}")
    print("Dashboard: http://127.0.0.1:8100")
    return cmd_serve()


def cmd_scheduler() -> int:
    from calibration_engine.ingest.scheduler import main as scheduler_main
    scheduler_main()
    return 0


def cmd_agent() -> int:
    """Run one agent mission: main.py agent <mission> key=value …"""
    from sable_agent.missions import MISSIONS
    from sable_agent.runtime import run_mission
    args = sys.argv[2:]
    if not args or args[0] not in MISSIONS:
        print(f"usage: main.py agent <{'|'.join(MISSIONS)}> key=value …")
        return 2
    mission = args[0]
    inputs  = dict(kv.split("=", 1) for kv in args[1:] if "=" in kv)
    wp = run_mission(mission, inputs)
    print(json.dumps({
        "run_id":  wp.run_id,   "status":   wp.status,
        "reason":  wp.failure_reason,       "tools":  wp.n_tool_calls,
        "elapsed": wp.elapsed_s, "model":   wp.model_fingerprint,
        "payload": wp.payload,   "citations": wp.citations,
    }, indent=2))
    return 0 if wp.status == "OK" else 1


def cmd_review() -> int:
    """Drain agent review queues interactively (the human side of the gates)."""
    from sable_agent import gates
    total = 0
    for gate in gates.GATE_FILES:
        items = gates.pending(gate)
        if not items:
            continue
        print(f"\n━━━ {gate} — {len(items)} pending")
        for it in items:
            total += 1
            print(json.dumps({k: it[k] for k in
                              ("run_id", "mission", "inputs", "payload", "citations")},
                             indent=2))
            try:
                ans = input("accept / reject / skip [a/r/s]? ").strip().lower()
            except EOFError:
                ans = "s"
            if ans == "a":
                gates.record_decision(gate, it["run_id"], "accept")
                if gate == "resolutions_queue" and it["payload"].get("proposed_outcome") in ("YES", "NO"):
                    from calibration_engine.store.db import get_conn, resolve_prediction
                    conn = get_conn()
                    resolve_prediction(conn, it["inputs"]["contract_id"],
                                       1 if it["payload"]["proposed_outcome"] == "YES" else 0)
                    conn.close()
                    print("→ resolved on the ledger")
            elif ans == "r":
                gates.record_decision(gate, it["run_id"], "reject")
    if total == 0:
        print("All queues empty.")
    return 0


def cmd_status() -> int:
    """One-screen, read-only operational health check."""
    from calibration_engine.store.db import get_conn
    from calibration_engine.store.ledger import verify_chain, fetch_events
    conn = get_conn()
    try:
        v        = verify_chain(conn)
        total    = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        resolved = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE outcome IS NOT NULL"
        ).fetchone()[0]
        last = fetch_events(conn, limit=1)
    finally:
        conn.close()

    from sable.decision.engine import STATE_PATH
    breaker = "closed"
    if STATE_PATH.exists() and json.loads(STATE_PATH.read_text()).get("open"):
        breaker = "OPEN — trading halted, manual reset required"

    from sable_agent import gates
    queues = {g: len(gates.pending(g)) for g in gates.GATE_FILES}

    print(f"chain:      ok={v['ok']} length={v['length']} head={v['head'][:16]}…")
    if last:
        print(f"last event: {last[0]['event_type']} @ {last[0]['t_appended']}")
    print(f"forecasts:  {total} total · {resolved} resolved · {total - resolved} open")
    print(f"breaker:    {breaker}")
    print("queues:     " + ", ".join(f"{g}={n}" for g, n in queues.items()))
    return 0 if v["ok"] else 1


def cmd_backup() -> int:
    """Online snapshot of the live DB; verifies the chain on the copy."""
    import os
    import sqlite3
    from datetime import datetime, timezone
    from calibration_engine.store.db import get_conn, DB_PATH
    from calibration_engine.store.ledger import verify_chain

    src_path = Path(os.environ.get("BLACK_ENTROPY_DB") or DB_PATH)
    dest_dir = src_path.parent / "backups"
    dest_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest  = dest_dir / f"{src_path.stem}-{stamp}.db"

    src = get_conn()
    try:
        dst = sqlite3.connect(str(dest))
        try:
            src.backup(dst)
            dst.row_factory = sqlite3.Row
            v = verify_chain(dst)
        finally:
            dst.close()
    finally:
        src.close()
    print(f"Backup:          {dest}")
    print(f"Chain on backup: ok={v['ok']} length={v['length']}")
    return 0 if v["ok"] else 1


def cmd_anchor() -> int:
    """Record the verified chain head in ANCHORS.md; committing that file to a
    public repository completes the external anchor (LEDGER_SPEC §6)."""
    from datetime import datetime, timezone
    from calibration_engine.store.db import get_conn
    from calibration_engine.store.ledger import verify_chain, append_event

    conn = get_conn()
    try:
        v = verify_chain(conn)
        if not v["ok"]:
            print(f"Refusing to anchor a broken chain (first bad seq: {v['first_bad_seq']})")
            return 1
        t = datetime.now(timezone.utc).isoformat()
        anchors = ROOT / "ANCHORS.md"
        if not anchors.exists():
            anchors.write_text(
                "# Anchor log\n\n"
                "`BE-06 · ANCHOR LOG · DISTRIBUTION: PUBLIC — UNRESTRICTED`\n\n"
                "Chain heads recorded by `python main.py anchor`. Committing this\n"
                "file to a public repository anchors the ledger outside the\n"
                "operator's control ([docs/LEDGER_SPEC.md](docs/LEDGER_SPEC.md) §6):\n"
                "backdating then requires forging third-party history.\n\n"
                "| anchored (UTC) | chain length | head hash |\n"
                "|---|---|---|\n"
            )
        with anchors.open("a") as f:
            f.write(f"| {t} | {v['length']} | `{v['head']}` |\n")
        append_event(conn, "NOTE", {
            "kind":            "anchor",
            "anchored_head":   v["head"],
            "anchored_length": v["length"],
            "target":          "ANCHORS.md",
        })
    finally:
        conn.close()
    print(f"Anchored head {v['head'][:16]}… (length {v['length']}) → ANCHORS.md")
    print("Commit ANCHORS.md (and optionally stamp it with OpenTimestamps) to complete the anchor.")
    return 0


def cmd_commit() -> int:
    """Commitment for a private forecast: main.py commit '<payload json>'"""
    from calibration_engine.store.ledger import commitment, new_salt
    if len(sys.argv) < 3:
        print("usage: main.py commit '<payload json>'")
        return 2
    try:
        payload = json.loads(sys.argv[2])
    except json.JSONDecodeError as e:
        print(f"payload is not valid JSON: {e}")
        return 2
    salt = new_salt()
    print(json.dumps({"commitment": commitment(payload, salt), "salt": salt}, indent=2))
    print("Publish the commitment now; keep payload and salt private until reveal.",
          file=sys.stderr)
    return 0


def cmd_reveal() -> int:
    """Check a reveal: main.py reveal '<payload json>' <salt> <published_hash>"""
    from calibration_engine.store.ledger import verify_commitment
    if len(sys.argv) < 5:
        print("usage: main.py reveal '<payload json>' <salt> <published_hash>")
        return 2
    try:
        payload = json.loads(sys.argv[2])
    except json.JSONDecodeError as e:
        print(f"payload is not valid JSON: {e}")
        return 2
    ok = verify_commitment(payload, sys.argv[3], sys.argv[4])
    print(json.dumps({"ok": ok}))
    return 0 if ok else 1


def cmd_all() -> int:
    for name in ("init", "cycle", "watch", "report", "verify"):
        print(f"\n━━━ {name} " + "━" * (50 - len(name)))
        rc = COMMANDS[name]()
        if rc != 0:
            print(f"'{name}' failed (exit {rc}) — stopping.")
            return rc
    return 0


COMMANDS = {
    "init":      cmd_init,
    "cycle":     cmd_cycle,
    "watch":     cmd_watch,
    "report":    cmd_report,
    "verify":    cmd_verify,
    "test":      cmd_test,
    "serve":     cmd_serve,
    "demo":      cmd_demo,
    "scheduler": cmd_scheduler,
    "agent":     cmd_agent,
    "review":    cmd_review,
    "status":    cmd_status,
    "backup":    cmd_backup,
    "anchor":    cmd_anchor,
    "commit":    cmd_commit,
    "reveal":    cmd_reveal,
    "all":       cmd_all,
}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Black Entropy — calibrated forecasting stack",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Run everything from here:")[1],
    )
    ap.add_argument("command", choices=COMMANDS, nargs="?", default="all")
    ap.add_argument("rest", nargs="*",
                    help="extra args for 'agent' (key=value), 'commit' (payload), "
                         "'reveal' (payload salt hash)")
    args = ap.parse_args()
    return COMMANDS[args.command]()


if __name__ == "__main__":
    sys.exit(main())
