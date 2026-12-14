"""The pinned checkpoint table, and the three ways it can go wrong.

Checkpoints are the one part of this pipeline that nothing upstream verifies:
rc-foundry registers every one of them with `sha256=None`, and `foundry
install` decides a file is present by asking whether it exists. A 27 MB stub
standing in for a 2.7 GB checkpoint cost a real GPU run on 14 Dec 2026, and
printed "Installation complete!" while doing it.

So the table is pinned in `data/checkpoints.json`, and the paste-and-run
downloader carries a copy of it - it has to, because it runs on a box with no
checkout. A copy can drift, which is what the first test is for. The rest
cover the failures the verifier is supposed to catch: a truncated file, a file
of the right size that is the wrong file, and upstream moving a checkpoint out
from under our pin.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PINNED = ROOT / "data" / "checkpoints.json"
FETCH = ROOT / "scripts" / "fetch_assets.sh"


def _load_verifier():
    spec = importlib.util.spec_from_file_location(
        "verify_checkpoints", ROOT / "scripts" / "verify_checkpoints.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


V = _load_verifier()


def _doc() -> dict:
    return json.loads(PINNED.read_text())


def _shell_rows() -> dict[str, dict]:
    """The name|filename|url|bytes|sha256 table out of fetch_assets.sh."""
    text = FETCH.read_text()
    match = re.search(r"ASSET_ROWS='\n(.*?)\n'", text, re.S)
    assert match, "ASSET_ROWS table not found in fetch_assets.sh"
    rows = {}
    for line in match.group(1).strip().splitlines():
        name, filename, url, size, sha = line.split("|")
        rows[name] = {"filename": filename, "url": url,
                      "bytes": int(size), "sha256": sha}
    return rows


# ------------------------------------------------------ the copy cannot drift

def test_shell_table_matches_the_pinned_json():
    """fetch_assets.sh must be pasteable without a checkout, so it carries its
    own copy of the table. This is the only thing stopping the copy drifting."""
    pinned = _doc()["checkpoints"]
    shell = _shell_rows()
    assert set(shell) == set(pinned), (
        "fetch_assets.sh and data/checkpoints.json name different checkpoints")
    for name, row in shell.items():
        for field in ("filename", "url", "bytes", "sha256"):
            assert row[field] == pinned[name][field], (
                f"{name}.{field} differs between fetch_assets.sh and "
                f"data/checkpoints.json")


def test_shell_name_lists_are_all_in_the_table():
    text = FETCH.read_text()
    shell = _shell_rows()
    for var in ("PILOT_NAMES", "ALL_NAMES"):
        match = re.search(rf'^{var}="([^"]*)"', text, re.M)
        assert match, f"{var} not found in fetch_assets.sh"
        for name in match.group(1).split():
            assert name in shell, f"{var} names {name}, which has no table row"


def test_every_pinned_entry_is_complete():
    for name, entry in _doc()["checkpoints"].items():
        assert entry["url"].startswith("https://"), name
        assert entry["bytes"] > 1_000_000, f"{name}: implausibly small pin"
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), (
            f"{name}: sha256 must be pinned for a checkpoint we actually use")
        assert entry["filename"] and "/" not in entry["filename"], name


def test_proteinmpnn_and_solublempnn_collide_on_size():
    """Recorded as a test because it is the reason a size check is not enough:
    these two are different files of exactly the same length."""
    doc = _doc()
    a = doc["checkpoints"]["proteinmpnn"]
    b = doc["not_used_here"]["solublempnn"]
    assert a["bytes"] == b["bytes"]
    assert a["sha256"] != b["sha256"]


# ------------------------------------------------------------ the verifier

class _Entry:
    """Stands in for rc-foundry's RegisteredCheckpoint."""

    def __init__(self, url: str, filename: str):
        self.url = url
        self.filename = filename
        self.sha256 = None  # as upstream really has it


def test_resolve_flags_upstream_moving_a_checkpoint():
    pinned = {"rfd3": {"filename": "rfd3_latest.ckpt",
                       "url": "https://example.invalid/a.ckpt",
                       "bytes": 10, "sha256": "0" * 64}}
    installed = {"rfd3": _Entry("https://example.invalid/MOVED.ckpt",
                                "rfd3_latest.ckpt")}
    entry, complaint = V.resolve("rfd3", pinned, installed)
    assert entry is not None
    assert complaint is not None and "no longer points" in complaint


def test_resolve_accepts_an_agreeing_registry():
    pinned = {"rfd3": {"filename": "rfd3_latest.ckpt",
                       "url": "https://example.invalid/a.ckpt",
                       "bytes": 10, "sha256": "0" * 64}}
    installed = {"rfd3": _Entry("https://example.invalid/a.ckpt",
                                "rfd3_latest.ckpt")}
    entry, complaint = V.resolve("rfd3", pinned, installed)
    assert complaint is None
    assert entry["bytes"] == 10


def test_resolve_rejects_an_unknown_name():
    entry, complaint = V.resolve("not-a-model", {}, {})
    assert entry is None
    assert "not a registered checkpoint" in complaint


def test_resolve_allows_a_registered_but_unpinned_checkpoint():
    installed = {"rfd3na": _Entry("https://example.invalid/na.ckpt", "na.ckpt")}
    entry, complaint = V.resolve("rfd3na", {}, installed)
    assert complaint is None
    assert entry["bytes"] is None and entry["sha256"] is None


def _fake_dir(tmp_path: Path, name: str, data: bytes) -> Path:
    (tmp_path / name).write_bytes(data)
    return tmp_path


def test_main_catches_a_truncated_file(tmp_path, monkeypatch, capsys):
    """The failure actually observed: a stub of the right name, skipped
    forever by `foundry install` because it exists."""
    payload = b"x" * 27
    ckpt = _fake_dir(tmp_path, "stub.ckpt", payload)
    monkeypatch.setattr(V, "pinned_table", lambda: {
        "demo": {"filename": "stub.ckpt", "url": "https://example.invalid/s",
                 "bytes": 2690316669, "sha256": "0" * 64}})
    monkeypatch.setattr(V, "installed_registry", dict)
    monkeypatch.setattr(V, "remote_size", lambda url: 2690316669)
    assert V.main(["prog", str(ckpt), "demo"]) == 1
    assert "27 bytes on disk" in capsys.readouterr().out


def test_main_catches_right_size_wrong_file(tmp_path, monkeypatch, capsys):
    """The failure a size check cannot see, which is why --hash exists."""
    payload = b"wrong but the right length"
    ckpt = _fake_dir(tmp_path, "m.pt", payload)
    monkeypatch.setattr(V, "pinned_table", lambda: {
        "demo": {"filename": "m.pt", "url": "https://example.invalid/m",
                 "bytes": len(payload), "sha256": "a" * 64}})
    monkeypatch.setattr(V, "installed_registry", dict)
    monkeypatch.setattr(V, "remote_size", lambda url: len(payload))

    # Without --hash it passes, which is the honest limit of a size check.
    assert V.main(["prog", str(ckpt), "demo"]) == 0
    # With --hash it does not.
    assert V.main(["prog", str(ckpt), "demo", "--hash"]) == 1
    assert "wrong file" in capsys.readouterr().out


def test_main_passes_a_correct_file(tmp_path, monkeypatch, capsys):
    payload = b"the real thing"
    ckpt = _fake_dir(tmp_path, "m.pt", payload)
    monkeypatch.setattr(V, "pinned_table", lambda: {
        "demo": {"filename": "m.pt", "url": "https://example.invalid/m",
                 "bytes": len(payload),
                 "sha256": hashlib.sha256(payload).hexdigest()}})
    monkeypatch.setattr(V, "installed_registry", dict)
    monkeypatch.setattr(V, "remote_size", lambda url: len(payload))
    assert V.main(["prog", str(ckpt), "demo", "--hash"]) == 0
    out = capsys.readouterr().out
    assert "sha256 matches" in out


def test_main_does_not_invent_a_failure_when_the_server_is_silent(
        tmp_path, monkeypatch, capsys):
    """A server that declines to give a Content-Length is not evidence of a
    bad file. Reporting one would send a run back to re-download 5.7 GB."""
    payload = b"fine"
    ckpt = _fake_dir(tmp_path, "m.pt", payload)
    monkeypatch.setattr(V, "pinned_table", lambda: {
        "demo": {"filename": "m.pt", "url": "https://example.invalid/m",
                 "bytes": len(payload),
                 "sha256": hashlib.sha256(payload).hexdigest()}})
    monkeypatch.setattr(V, "installed_registry", dict)
    monkeypatch.setattr(V, "remote_size", lambda url: None)
    assert V.main(["prog", str(ckpt), "demo"]) == 0
    assert "server gave no length" in capsys.readouterr().out


def test_main_reports_a_missing_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(V, "pinned_table", lambda: {
        "demo": {"filename": "absent.pt", "url": "https://example.invalid/m",
                 "bytes": 10, "sha256": "0" * 64}})
    monkeypatch.setattr(V, "installed_registry", dict)
    assert V.main(["prog", str(tmp_path), "demo"]) == 1
    assert "is missing" in capsys.readouterr().out


def test_sha256_of_reads_in_blocks(tmp_path):
    """Hashing is chunked because these files are gigabytes."""
    payload = b"z" * (3 * 1024 * 1024 + 7)
    path = tmp_path / "big.bin"
    path.write_bytes(payload)
    assert V.sha256_of(path) == hashlib.sha256(payload).hexdigest()


def test_unknown_option_is_refused(capsys):
    assert V.main(["prog", "/tmp", "rfd3", "--hsah"]) == 2
    assert "unknown option" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform == "win32", reason="shell script")
def test_fetch_script_is_syntactically_valid():
    import subprocess
    assert subprocess.run(["bash", "-n", str(FETCH)]).returncode == 0
    assert subprocess.run(
        ["bash", "-n", str(ROOT / "scripts" / "runpod_pilot.sh")]).returncode == 0
