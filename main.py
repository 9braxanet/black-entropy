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
    python main.py anchor      # record the chain head in ANCHORS.md + OTS stamp + signature
    python main.py anchor upgrade   # upgrade pending OpenTimestamps receipts to Bitcoin
    python main.py anchor verify    # re-check every anchor row's signature + receipt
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


# ── anchoring: OpenTimestamps receipts + Ed25519 (SSH) signatures ────────────
#
# Each `main.py anchor` run records one row in ANCHORS.md and derives one
# canonical byte string from it. That exact string is what gets OTS-stamped
# AND SSH-signed, so a third party can re-derive it from the public row alone:
#
#     black-entropy-anchor-v1\n<anchored (UTC)>\n<chain length>\n<head hash>\n
#
# (four LF-terminated lines: a fixed domain tag, then the row's three cells;
# the SSH signature additionally carries the namespace "black-entropy-anchor").
#
# Artifacts, all in anchors/ (git-tracked, never secret):
#     <first16-of-head>.msg   the exact stamped/signed bytes (convenience copy)
#     <first16-of-head>.ots   OpenTimestamps receipt (needs `ots`, optional)
#     <first16-of-head>.sig   SSH signature (needs a configured key, optional)
#     allowed_signers         operator public key, `ssh-keygen -Y verify` format
#
# The private key is NEVER stored in the repo: point BLACK_ENTROPY_SIGNING_KEY
# at an Ed25519 SSH key (e.g. ~/.ssh/id_ed25519). Both layers degrade to a
# one-line notice when their tool or key is absent — anchoring never fails
# because stamping or signing could not run.

ANCHOR_MESSAGE_TAG = "black-entropy-anchor-v1"
SSH_SIG_NAMESPACE  = "black-entropy-anchor"


def anchor_message(t: str, length: int, head: str) -> bytes:
    """The exact bytes stamped and signed for one ANCHORS.md row (see above)."""
    return f"{ANCHOR_MESSAGE_TAG}\n{t}\n{length}\n{head}\n".encode("utf-8")


def _anchor_rows() -> list[tuple[str, int, str]]:
    """(t, length, head) for every data row of ANCHORS.md, in file order."""
    import re
    anchors_md = ROOT / "ANCHORS.md"
    if not anchors_md.exists():
        return []
    row = re.compile(r"^\|\s*(\S+)\s*\|\s*(\d+)\s*\|\s*`([0-9a-f]{64})`\s*\|\s*$")
    return [(m.group(1), int(m.group(2)), m.group(3))
            for m in map(row.match, anchors_md.read_text().splitlines()) if m]


def _ots_bin() -> str | None:
    """Resolve the `ots` client: PATH first, then the running interpreter's
    own bin dir — pip installs it next to python, which is NOT on PATH when
    main.py runs as .venv/bin/python without the venv activated."""
    import shutil
    found = shutil.which("ots")
    if found:
        return found
    local = Path(sys.executable).parent / "ots"
    return str(local) if local.exists() else None


def _ots_stamp(msg_path: Path) -> None:
    """OTS-stamp msg_path → sibling <head16>.ots. Degrades, never raises."""
    import subprocess
    ots = _ots_bin()
    if ots is None:
        print("stamp: `ots` not installed — skipped (pip install opentimestamps-client)")
        return
    produced = msg_path.parent / (msg_path.name + ".ots")   # ots writes <file>.ots
    receipt  = msg_path.with_suffix(".ots")                 # we keep <head16>.ots
    try:
        r = subprocess.run([ots, "stamp", str(msg_path)],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"stamp: ots failed ({e}) — anchor recorded, receipt skipped")
        return
    if r.returncode != 0 or not produced.exists():
        detail = (r.stderr or r.stdout).strip().splitlines()
        print(f"stamp: ots failed ({detail[-1] if detail else 'no output'}) "
              "— anchor recorded, receipt skipped")
        produced.unlink(missing_ok=True)
        return
    produced.replace(receipt)
    print(f"stamp: receipt → anchors/{receipt.name} "
          "(pending — run `main.py anchor upgrade` once Bitcoin confirms)")


def _ots_status(receipt: Path) -> str:
    """Receipt state via `ots info` (offline): confirmed | pending | unknown."""
    import subprocess
    ots = _ots_bin()
    if ots is None:
        return "unknown"
    try:
        r = subprocess.run([ots, "info", str(receipt)],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    out = r.stdout + r.stderr
    if "BitcoinBlockHeaderAttestation" in out:
        return "confirmed"
    if "PendingAttestation" in out:
        return "pending"
    return "unknown"


def _sign_anchor(msg_path: Path) -> None:
    """Detached SSH signature over msg_path → sibling <head16>.sig.
    Writes anchors/allowed_signers on first use. Degrades, never raises."""
    import os
    import subprocess
    key = os.environ.get("BLACK_ENTROPY_SIGNING_KEY")
    if not key:
        print("sign:  BLACK_ENTROPY_SIGNING_KEY not set — signature skipped")
        return
    key      = str(Path(key).expanduser())
    allowed  = msg_path.parent / "allowed_signers"
    produced = msg_path.parent / (msg_path.name + ".sig")   # ssh-keygen writes <file>.sig
    sig      = msg_path.with_suffix(".sig")                 # we keep <head16>.sig
    try:
        if not allowed.exists():
            principal = os.environ.get("BLACK_ENTROPY_SIGNING_ID", "black-entropy-operator")
            pub = subprocess.run(["ssh-keygen", "-y", "-f", key],
                                 capture_output=True, text=True, timeout=10)
            if pub.returncode != 0:
                print(f"sign:  cannot derive public key from {key} — signature skipped")
                return
            allowed.write_text(f"{principal} {pub.stdout.strip()}\n")
            print(f"sign:  anchors/allowed_signers written (principal `{principal}`)")
        r = subprocess.run(
            ["ssh-keygen", "-Y", "sign", "-f", key, "-n", SSH_SIG_NAMESPACE, str(msg_path)],
            capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"sign:  ssh-keygen failed ({e}) — signature skipped")
        return
    if r.returncode != 0 or not produced.exists():
        detail = (r.stderr or r.stdout).strip().splitlines()
        print(f"sign:  ssh-keygen failed ({detail[-1] if detail else 'no output'}) "
              "— signature skipped")
        produced.unlink(missing_ok=True)
        return
    produced.replace(sig)
    print(f"sign:  signature → anchors/{sig.name}")


def _anchor_upgrade() -> int:
    """`main.py anchor upgrade` — promote pending OTS receipts to Bitcoin
    attestations. Receipts stay 'pending' forever unless this runs."""
    import subprocess
    ots = _ots_bin()
    if ots is None:
        print("`ots` not installed — cannot upgrade receipts "
              "(pip install opentimestamps-client)")
        return 1
    adir     = ROOT / "anchors"
    receipts = sorted(adir.glob("*.ots")) if adir.exists() else []
    if not receipts:
        print("No receipts in anchors/ — nothing to upgrade.")
        return 0
    errors = 0
    for receipt in receipts:
        if _ots_status(receipt) == "confirmed":
            print(f"{receipt.name}: already confirmed")
            continue
        try:
            subprocess.run([ots, "upgrade", str(receipt)],
                           capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"{receipt.name}: upgrade failed ({e})")
            errors += 1
            continue
        (adir / (receipt.name + ".bak")).unlink(missing_ok=True)   # ots' pre-upgrade copy
        status = _ots_status(receipt)
        print(f"{receipt.name}: {status}"
              + ("" if status == "confirmed"
                 else " (calendar not aggregated yet — retry later)"))
    return 1 if errors else 0


def _anchor_verify() -> int:
    """`main.py anchor verify` — re-derive every row's message, check its
    signature against anchors/allowed_signers, report OTS receipt status."""
    import subprocess
    rows = _anchor_rows()
    if not rows:
        print("No anchor rows in ANCHORS.md — nothing to verify.")
        return 0
    adir      = ROOT / "anchors"
    allowed   = adir / "allowed_signers"
    principal = None
    if allowed.exists():
        lines     = [l.strip() for l in allowed.read_text().splitlines()]
        lines     = [l for l in lines if l and not l.startswith("#")]
        principal = lines[0].split()[0] if lines else None
    have_ots = _ots_bin() is not None
    if not have_ots:
        print("`ots` not installed — receipt status not checked")
    bad = 0
    for t, length, head in rows:
        msg    = anchor_message(t, length, head)
        base   = adir / head[:16]
        status = []
        ok     = True
        msg_f  = base.with_suffix(".msg")
        if msg_f.exists() and msg_f.read_bytes() != msg:
            status.append("MSG FILE MISMATCH")
            ok = False
        sig = base.with_suffix(".sig")
        if not sig.exists():
            status.append("unsigned")
        elif principal is None:
            status.append("SIG UNCHECKABLE (no anchors/allowed_signers)")
            ok = False
        else:
            try:
                r = subprocess.run(
                    ["ssh-keygen", "-Y", "verify", "-f", str(allowed),
                     "-I", principal, "-n", SSH_SIG_NAMESPACE, "-s", str(sig)],
                    input=msg, capture_output=True, timeout=10)
                if r.returncode == 0:
                    status.append("sig ok")
                else:
                    status.append("SIG FAILED")
                    ok = False
            except (OSError, subprocess.TimeoutExpired) as e:
                status.append(f"SIG UNCHECKABLE ({e})")
                ok = False
        receipt = base.with_suffix(".ots")
        if not receipt.exists():
            status.append("no receipt")
        elif have_ots:
            status.append(f"ots {_ots_status(receipt)}")
        else:
            status.append("receipt present")
        bad += 0 if ok else 1
        print(f"{head[:16]}…  length={length}  " + " · ".join(status))
    print(f"{len(rows)} row(s) checked, {bad} problem(s)")
    return 1 if bad else 0


def cmd_anchor() -> int:
    """Record the verified chain head in ANCHORS.md, OTS-stamp it, and sign it;
    committing ANCHORS.md and anchors/ to a public repository completes the
    external anchor (LEDGER_SPEC §6). Subcommands: `anchor upgrade` promotes
    pending OTS receipts, `anchor verify` re-checks every recorded row."""
    from datetime import datetime, timezone
    from calibration_engine.store.db import get_conn
    from calibration_engine.store.ledger import verify_chain, append_event

    rest = sys.argv[2:]
    if rest == ["upgrade"]:
        return _anchor_upgrade()
    if rest == ["verify"]:
        return _anchor_verify()
    if rest:
        print("usage: main.py anchor [upgrade|verify]")
        return 2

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
                "Each row is also OpenTimestamps-stamped and Ed25519-signed into\n"
                "[anchors/](anchors/) — `<first16-of-head>.ots` / `.sig`, exact signed\n"
                "bytes (`black-entropy-anchor-v1\\n<t>\\n<length>\\n<head>\\n`) in `.msg`,\n"
                "operator public key in `anchors/allowed_signers`;\n"
                "`python main.py anchor verify` re-checks every row.\n\n"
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

    import os
    msg_path = ROOT / "anchors" / f"{v['head'][:16]}.msg"
    if _ots_bin() is not None or os.environ.get("BLACK_ENTROPY_SIGNING_KEY"):
        msg_path.parent.mkdir(exist_ok=True)
        msg_path.write_bytes(anchor_message(t, v["length"], v["head"]))
    _ots_stamp(msg_path)     # `ots` absent        → one-line notice, nothing written
    _sign_anchor(msg_path)   # no key configured   → one-line notice, nothing written
    print("Commit ANCHORS.md and anchors/ to complete the anchor.")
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
                    help="extra args for 'agent' (key=value), 'anchor' (upgrade|verify), "
                         "'commit' (payload), 'reveal' (payload salt hash)")
    args = ap.parse_args()
    return COMMANDS[args.command]()


if __name__ == "__main__":
    sys.exit(main())
