"""
calibration_engine/tests/test_anchoring.py
`main.py anchor` cryptographic extras: OpenTimestamps receipts, Ed25519
(SSH) signatures, the `anchor upgrade` pass, and `anchor verify`.

Deterministic and offline: `ots` and `ssh-keygen` are faked through a
mocked subprocess.run everywhere except the two round-trip tests, which
use the real `ssh-keygen` (OpenSSH ≥ 8.2) on a throwaway key in tmp_path
— still no network, and skipped cleanly where the binary is missing.
"""
from __future__ import annotations
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import main as main_module
from ..store.db import get_conn, insert_prediction, PredictionRecord


needs_ssh_keygen = pytest.mark.skipif(shutil.which("ssh-keygen") is None,
                                      reason="ssh-keygen not on PATH")


@pytest.fixture(autouse=True)
def _isolated_runtime(monkeypatch, tmp_path):
    """Same isolation as test_ops, plus: anchor argv pinned, signing env
    cleared, and `ots` reported absent unless a test installs FakeTools —
    so no test can ever reach the network through a host-installed client."""
    import calibration_engine.store.db as db_module
    import sable.decision.engine as engine_module
    import sable_agent.gates as gates_module
    real_which = shutil.which
    monkeypatch.delenv("BLACK_ENTROPY_DB", raising=False)
    monkeypatch.delenv("BLACK_ENTROPY_SIGNING_KEY", raising=False)
    monkeypatch.delenv("BLACK_ENTROPY_SIGNING_ID", raising=False)
    monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "anchoring.db")
    monkeypatch.setattr(engine_module, "STATE_PATH", tmp_path / "circuit_state.json")
    monkeypatch.setattr(gates_module, "QUEUE_DIR", tmp_path / "queues")
    monkeypatch.setattr(main_module, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py", "anchor"])
    # _ots_bin is the single resolution seam (PATH + venv-bin fallback);
    # forcing it to None here keeps every test off a host-installed client.
    monkeypatch.setattr(main_module, "_ots_bin", lambda: None)
    monkeypatch.setattr(shutil, "which",
                        lambda name, *a, **kw: None if name == "ots"
                        else real_which(name, *a, **kw))


def _seed_one() -> None:
    conn = get_conn()
    insert_prediction(conn, PredictionRecord(
        contract_id="anc_001", venue="manifold",
        event_type="chokepoint_closure", p_sable=0.2, p_market=0.15,
    ))
    conn.close()


# ── fake external tools ───────────────────────────────────────────────────────

class FakeTools:
    """Stands in for subprocess.run: fabricates `ots` and `ssh-keygen`
    deterministically, recording every invocation in .calls."""

    def __init__(self):
        self.calls      = []    # every argv list, in order
        self.ots_state  = {}    # receipt filename → "pending" | "confirmed"
        self.stamp_rc   = 0
        self.sign_rc    = 0
        self.upgrade_to = "confirmed"

    def run(self, argv, **kwargs):
        self.calls.append(list(argv))
        if argv[0] == "ots":
            return self._ots(argv)
        if argv[0] == "ssh-keygen":
            return self._ssh(argv)
        raise AssertionError(f"unexpected tool invocation: {argv}")

    @staticmethod
    def _done(rc=0, out="", err=""):
        return subprocess.CompletedProcess(args=[], returncode=rc,
                                           stdout=out, stderr=err)

    def _ots(self, argv):
        verb, target = argv[1], Path(argv[2])
        if verb == "stamp":
            if self.stamp_rc == 0:
                Path(str(target) + ".ots").write_bytes(b"\x00fake-ots-proof")
                self.ots_state[target.with_suffix(".ots").name] = "pending"
            return self._done(self.stamp_rc, err="Error! Calendar unreachable"
                              if self.stamp_rc else "")
        if verb == "info":
            state = self.ots_state.get(target.name, "pending")
            line  = ("verify BitcoinBlockHeaderAttestation(934001)"
                     if state == "confirmed" else
                     "verify PendingAttestation('https://a.pool.opentimestamps.org')")
            return self._done(0, out=line + "\n")
        if verb == "upgrade":
            Path(str(target) + ".bak").write_bytes(b"\x00bak")
            self.ots_state[target.name] = self.upgrade_to
            return self._done(0, out="Success!\n")
        raise AssertionError(f"unexpected ots verb: {argv}")

    def _ssh(self, argv):
        if argv[1] == "-y":
            return self._done(0, out="ssh-ed25519 AAAAC3NzFAKEKEY operator@test\n")
        if argv[1:3] == ["-Y", "sign"]:
            if self.sign_rc == 0:
                Path(argv[-1] + ".sig").write_text(
                    "-----BEGIN SSH SIGNATURE-----\nfake\n-----END SSH SIGNATURE-----\n")
            return self._done(self.sign_rc, err="Couldn't load key"
                              if self.sign_rc else "")
        if argv[1:3] == ["-Y", "verify"]:
            return self._done(0, out="Good signature\n")
        raise AssertionError(f"unexpected ssh-keygen argv: {argv}")


@pytest.fixture
def fake_tools(monkeypatch):
    ft = FakeTools()
    monkeypatch.setattr(subprocess, "run", ft.run)
    # Resolve `ots` to its bare name so FakeTools' argv[0] == "ots" matcher
    # sees every call; subprocess.run is mocked, so nothing real executes.
    monkeypatch.setattr(main_module, "_ots_bin", lambda: "ots")
    monkeypatch.setattr(shutil, "which", lambda name, *a, **kw: f"/fake/bin/{name}")
    return ft


# ── the signed/stamped byte string ────────────────────────────────────────────

class TestAnchorMessage:

    def test_exact_bytes(self):
        assert main_module.anchor_message(
            "2026-12-21T00:00:00+00:00", 7, "ab" * 32
        ) == (b"black-entropy-anchor-v1\n2026-12-21T00:00:00+00:00\n7\n"
              + b"ab" * 32 + b"\n")

    def test_row_parser_reads_what_anchor_wrote(self, tmp_path):
        _seed_one()
        assert main_module.cmd_anchor() == 0
        (t, length, head) = main_module._anchor_rows()[0]
        assert length == 1 and len(head) == 64
        assert t.endswith("+00:00")


# ── graceful degradation ──────────────────────────────────────────────────────

class TestAnchorDegradation:

    def test_no_tools_is_todays_behaviour_plus_notices(self, tmp_path, capsys):
        _seed_one()
        assert main_module.cmd_anchor() == 0
        out = capsys.readouterr().out
        assert "Anchored head" in out
        assert "stamp: `ots` not installed" in out
        assert "sign:  BLACK_ENTROPY_SIGNING_KEY not set" in out
        assert not (tmp_path / "anchors").exists()      # nothing half-created
        rows = [l for l in (tmp_path / "ANCHORS.md").read_text().splitlines()
                if l.startswith("| 2")]
        assert len(rows) == 1

    def test_stamp_failure_never_fails_anchor(self, tmp_path, capsys, fake_tools):
        fake_tools.stamp_rc = 1                          # e.g. network down
        _seed_one()
        assert main_module.cmd_anchor() == 0
        out = capsys.readouterr().out
        assert "Anchored head" in out and "receipt skipped" in out
        assert list((tmp_path / "anchors").glob("*.ots")) == []
        assert len(main_module._anchor_rows()) == 1      # row still recorded

    def test_sign_failure_never_fails_anchor(self, tmp_path, capsys, fake_tools,
                                             monkeypatch):
        fake_tools.sign_rc = 1
        monkeypatch.setenv("BLACK_ENTROPY_SIGNING_KEY", str(tmp_path / "op_key"))
        _seed_one()
        assert main_module.cmd_anchor() == 0
        assert "signature skipped" in capsys.readouterr().out
        assert list((tmp_path / "anchors").glob("*.sig")) == []

    def test_unknown_subcommand_is_rejected(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "frobnicate"])
        assert main_module.cmd_anchor() == 2
        assert "usage" in capsys.readouterr().out


# ── receipt + signature artifact flow ─────────────────────────────────────────

class TestStampAndSign:

    def test_artifacts_named_by_first16_of_head(self, tmp_path, fake_tools,
                                                monkeypatch):
        monkeypatch.setenv("BLACK_ENTROPY_SIGNING_KEY", str(tmp_path / "op_key"))
        _seed_one()
        assert main_module.cmd_anchor() == 0
        (t, length, head) = main_module._anchor_rows()[0]
        adir = tmp_path / "anchors"
        assert (adir / f"{head[:16]}.msg").read_bytes() == \
            main_module.anchor_message(t, length, head)
        assert (adir / f"{head[:16]}.ots").exists()
        assert (adir / f"{head[:16]}.sig").exists()
        assert not list(adir.glob("*.msg.*"))   # tool-native names renamed away

    def test_allowed_signers_written_once_with_principal(self, tmp_path,
                                                         fake_tools, monkeypatch):
        monkeypatch.setenv("BLACK_ENTROPY_SIGNING_KEY", str(tmp_path / "op_key"))
        monkeypatch.setenv("BLACK_ENTROPY_SIGNING_ID", "ops@blackentropy")
        _seed_one()
        assert main_module.cmd_anchor() == 0
        assert main_module.cmd_anchor() == 0
        allowed = (tmp_path / "anchors" / "allowed_signers").read_text()
        assert allowed.startswith("ops@blackentropy ssh-ed25519 ")
        assert sum(1 for c in fake_tools.calls
                   if c[:2] == ["ssh-keygen", "-y"]) == 1   # derived once, reused


# ── upgrade pass ──────────────────────────────────────────────────────────────

class TestAnchorUpgrade:

    @staticmethod
    def _receipt(tmp_path, name="aaaabbbbccccdddd") -> Path:
        adir = tmp_path / "anchors"
        adir.mkdir(exist_ok=True)
        p = adir / f"{name}.ots"
        p.write_bytes(b"\x00fake-ots-proof")
        return p

    def test_pending_receipt_gets_upgraded(self, tmp_path, capsys, fake_tools,
                                           monkeypatch):
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "upgrade"])
        p = self._receipt(tmp_path)
        fake_tools.ots_state[p.name] = "pending"
        assert main_module.cmd_anchor() == 0
        assert ["ots", "upgrade", str(p)] in fake_tools.calls
        assert "confirmed" in capsys.readouterr().out
        assert not Path(str(p) + ".bak").exists()        # ots' .bak cleaned up

    def test_confirmed_receipt_is_left_alone(self, tmp_path, capsys, fake_tools,
                                             monkeypatch):
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "upgrade"])
        p = self._receipt(tmp_path)
        fake_tools.ots_state[p.name] = "confirmed"
        assert main_module.cmd_anchor() == 0
        assert not any(c[:2] == ["ots", "upgrade"] for c in fake_tools.calls)
        assert "already confirmed" in capsys.readouterr().out

    def test_unaggregated_receipt_stays_pending(self, tmp_path, capsys,
                                                fake_tools, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "upgrade"])
        p = self._receipt(tmp_path)
        fake_tools.ots_state[p.name] = "pending"
        fake_tools.upgrade_to        = "pending"
        assert main_module.cmd_anchor() == 0             # pending ≠ error
        assert "retry later" in capsys.readouterr().out

    def test_upgrade_without_ots_fails_loudly(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "upgrade"])
        assert main_module.cmd_anchor() == 1
        assert "not installed" in capsys.readouterr().out

    def test_upgrade_with_no_receipts_is_a_noop(self, fake_tools, monkeypatch,
                                                capsys):
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "upgrade"])
        assert main_module.cmd_anchor() == 0
        assert "nothing to upgrade" in capsys.readouterr().out


# ── verify pass ───────────────────────────────────────────────────────────────

class TestAnchorVerify:

    def test_unsigned_rows_reported_not_failed(self, capsys, monkeypatch):
        _seed_one()
        assert main_module.cmd_anchor() == 0             # degraded: row only
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "verify"])
        assert main_module.cmd_anchor() == 0
        out = capsys.readouterr().out
        assert "unsigned" in out and "0 problem(s)" in out

    def test_message_file_mismatch_fails(self, tmp_path, capsys, monkeypatch):
        _seed_one()
        assert main_module.cmd_anchor() == 0
        (_, _, head) = main_module._anchor_rows()[0]
        adir = tmp_path / "anchors"
        adir.mkdir(exist_ok=True)
        (adir / f"{head[:16]}.msg").write_bytes(b"not the message\n")
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "verify"])
        assert main_module.cmd_anchor() == 1
        assert "MSG FILE MISMATCH" in capsys.readouterr().out

    def test_sig_without_allowed_signers_is_a_problem(self, tmp_path, capsys,
                                                      monkeypatch):
        _seed_one()
        assert main_module.cmd_anchor() == 0
        (_, _, head) = main_module._anchor_rows()[0]
        adir = tmp_path / "anchors"
        adir.mkdir(exist_ok=True)
        (adir / f"{head[:16]}.sig").write_text("-----BEGIN SSH SIGNATURE-----\nx\n")
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "verify"])
        assert main_module.cmd_anchor() == 1
        assert "no anchors/allowed_signers" in capsys.readouterr().out

    def test_verify_reports_signature_and_receipt_status(self, tmp_path, capsys,
                                                         fake_tools, monkeypatch):
        monkeypatch.setenv("BLACK_ENTROPY_SIGNING_KEY", str(tmp_path / "op_key"))
        _seed_one()
        assert main_module.cmd_anchor() == 0
        (_, _, head) = main_module._anchor_rows()[0]
        fake_tools.ots_state[f"{head[:16]}.ots"] = "confirmed"
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "verify"])
        assert main_module.cmd_anchor() == 0
        out = capsys.readouterr().out
        assert "sig ok" in out and "ots confirmed" in out and "0 problem(s)" in out


# ── real-crypto round trip (throwaway key; still offline) ────────────────────

def _real_key(tmp_path, monkeypatch) -> None:
    key = tmp_path / "op_key"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)],
                   check=True, capture_output=True)
    monkeypatch.setenv("BLACK_ENTROPY_SIGNING_KEY", str(key))


class TestRealSignatureRoundTrip:

    @needs_ssh_keygen
    def test_sign_then_verify_ok(self, tmp_path, capsys, monkeypatch):
        _real_key(tmp_path, monkeypatch)
        _seed_one()
        assert main_module.cmd_anchor() == 0
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "verify"])
        assert main_module.cmd_anchor() == 0
        out = capsys.readouterr().out
        assert "sig ok" in out and "0 problem(s)" in out

    @needs_ssh_keygen
    def test_tampered_row_fails_verify(self, tmp_path, capsys, monkeypatch):
        _real_key(tmp_path, monkeypatch)
        _seed_one()
        assert main_module.cmd_anchor() == 0
        anchors_md = tmp_path / "ANCHORS.md"                 # forge the length
        anchors_md.write_text(anchors_md.read_text().replace("| 1 |", "| 9 |"))
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor", "verify"])
        assert main_module.cmd_anchor() == 1
        assert "SIG FAILED" in capsys.readouterr().out
