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
import subprocess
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


# --------------------------------------------- the two GPU scripts agree

FOLD_SCRIPT = ROOT / "scripts" / "runpod_fold.sh"
PILOT_SCRIPT = ROOT / "scripts" / "runpod_pilot.sh"
COMPLEX_SCRIPT = ROOT / "scripts" / "runpod_complex.sh"
POD_SCRIPTS = (PILOT_SCRIPT, FOLD_SCRIPT, COMPLEX_SCRIPT)
BEGIN = "# >>> SHARED PROLOGUE"
END = "# <<< SHARED PROLOGUE"


def _shared_block(path: Path) -> str:
    text = path.read_text()
    start = text.index(BEGIN)
    start = text.index("\n", text.index("\n", start) + 1)  # past the comment
    start = text.index("say() {", start)
    end = text.index(END, start)
    return text[start:end]


def test_the_pod_scripts_share_one_prologue():
    """Every pod script has to carry the work-directory probe, the asset
    discovery, the checkout search and the install step, because each runs
    before any checkout of this repository exists and so none can source a
    file from it. Duplication is therefore unavoidable; drift is not."""
    pilot = _shared_block(PILOT_SCRIPT)
    for other in (FOLD_SCRIPT, COMPLEX_SCRIPT):
        assert pilot == _shared_block(other), (
            f"the shared prologue has drifted between runpod_pilot.sh and "
            f"{other.name}; copy one over the other")
    assert "pick_work" in pilot and "pick_assets" in pilot
    assert "heartbeat_start" in pilot


def test_each_script_sets_its_own_campaign():
    for path, campaign in ((PILOT_SCRIPT, "campaigns/dq8-binder-pilot"),
                           (FOLD_SCRIPT, "campaigns/dq8-binder-fold"),
                           (COMPLEX_SCRIPT, "campaigns/dq8-binder-complex")):
        text = path.read_text()
        assert f'CAMPAIGN="{campaign}"' in text, path.name
        # ...and before the shared block, which refers to it.
        assert text.index(f'CAMPAIGN="{campaign}"') < text.index(BEGIN)


def _python_blocks(path: Path) -> list[str]:
    """Every `python3 -c "..."` body in a shell script."""
    text = path.read_text()
    blocks, index = [], 0
    needle = 'python3 -c "'
    while True:
        start = text.find(needle, index)
        if start == -1:
            return blocks
        start += len(needle)
        # Every one of these bodies quotes with ' inside, so the next
        # unescaped " closes it. Asserted below, because if one ever uses a
        # double quote this extractor would silently return a truncated block
        # and the test would pass on nothing.
        end = start
        while True:
            end = text.index('"', end)
            if text[end - 1] != "\\":
                break
            end += 1
        blocks.append(text[start:end])
        index = end + 1


def test_every_embedded_python_block_compiles():
    """A syntax error in one of these would surface on a GPU that bills by the
    hour, several steps into a run, after the weights had been downloaded."""
    import re
    found = 0
    for path in (PILOT_SCRIPT, FOLD_SCRIPT, FETCH):
        blocks = _python_blocks(path)
        found += len(blocks)
        for i, block in enumerate(blocks):
            # A body containing a double quote would have been cut short by
            # the extractor above, and this test would then pass on a
            # fragment. Catch that rather than discover it on the pod.
            assert '"' not in block, f"{path.name} block {i} contains a quote"
            # Shell expansions, replaced with something Python can parse:
            # $(...) becomes a word, $VAR becomes 0 (valid inside a string
            # literal and valid as a number outside one).
            source = re.sub(r"\$\([^)]*\)", "X", block)
            source = re.sub(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?", "0", source)
            try:
                compile(source, f"{path.name}:block{i}", "exec")
            except SyntaxError as exc:  # pragma: no cover - the point of the test
                raise AssertionError(
                    f"{path.name} block {i} does not compile: {exc}\n"
                    f"{source[:400]}") from exc
    # Not a vacuous pass: the fold script alone carries more than a dozen.
    assert found >= 15, f"only {found} python blocks found; the extractor broke"


def test_the_fold_script_measures_before_it_spends():
    """The cost of a forward fold is unknown to within an order of magnitude.
    The script must fold a handful, measure, and compare with the registered
    budget before committing to the rest."""
    text = FOLD_SCRIPT.read_text()
    assert "fold_probe.json" in text
    assert "PROJECTED_MIN" in text
    assert "FOLD_BUDGET_MIN" in text
    # The probe's output has to be kept, not thrown away: skip_existing means
    # the five measured are five of the set eventually folded.
    assert "skip_existing=true" in text
    assert text.index("fold_probe.json") < text.index("fold the rest")


def test_the_pod_work_directories_are_ignored_at_the_root_only():
    """An unanchored `dq8-binder-fold/` in .gitignore matches a directory of
    that name at ANY depth, which silently excluded the whole of
    campaigns/dq8-binder-fold/ - definition, registration and write-up - from
    `git add -A`. Nothing complained; `git check-ignore` found it."""
    import subprocess
    for path in ("campaigns/dq8-binder-fold/campaign.yaml",
                 "campaigns/dq8-binder-pilot/campaign.yaml"):
        done = subprocess.run(["git", "check-ignore", "-q", path],
                              cwd=ROOT, capture_output=True)
        assert done.returncode != 0, f".gitignore excludes {path}"
    text = (ROOT / ".gitignore").read_text()
    for pattern in ("dq8-pilot/", "dq8-binder-fold/", "dq8-assets/"):
        assert f"/{pattern}" in text, f"{pattern} must be anchored to the root"


# ------------------------------- a step that did not run is not a zero result
# Both of these produced a confident "nothing survived / control run" from a
# step that had actually failed or never happened, which is the shape of every
# mistake this project has made: a plausible number where there should have
# been a refusal.


def test_the_survivor_gate_tells_a_crash_apart_from_a_real_zero():
    text = FOLD_SCRIPT.read_text()
    gate = text.split("14. complex arm", 1)[1]
    assert "survivors.err" in gate
    assert "THE SURVIVOR GATE FAILED TO RUN" in gate
    # The old form swallowed the error and substituted zero, which the next
    # line then reported as the pre-registered expected outcome.
    assert "2>/dev/null || echo 0" not in gate
    assert (gate.index("N_SURVIVORS=error")
            < gate.index('echo "Nothing to fold as a complex.'))


def test_the_scramble_decoy_is_scored_and_not_only_folded():
    """Folding ten decoys and never scoring them leaves the control with no
    number at all, while the run still prints that it ran."""
    text = FOLD_SCRIPT.read_text()
    block = text.split("12. scramble decoy control", 1)[1].split("13.", 1)[0]
    assert "write_scramble_inputs" in block
    assert "folds_scramble" in block
    assert "mode='scramble'" in block
    assert "filter_discriminates" in block


def test_the_rehearsal_cannot_publish_into_the_campaign_it_rehearses():
    """It copies campaign.yaml and published/ into its own work directory,
    because score_designs and score_folds publish, and a fixture's numbers in
    a published/ directory are indistinguishable from a run's."""
    source = (ROOT / "scripts" / "rehearse_scoring.py").read_text()
    compile(source, "rehearse_scoring.py", "exec")
    assert "shutil.copytree(source / \"published\", campaign / \"published\")" in source
    body = source.split("def main", 1)[1]
    assert "work / source.name" in body


# ------------------------------------------- counters the budget guard trusts
# The fold step folds five, measures, and projects the cost of the rest against
# a registered budget. The projection is only as good as the count of what was
# folded, and in the first real run both counters counted FILES where they meant
# examples: the FASTA mpnn writes per backbone was counted as a designed
# structure, and rf3's per-sample subdirectories were counted as predictions -
# six files an example at diffusion_batch_size=5. The measured cost came out six
# times too cheap and the run was projected at 13 minutes and took 60.


def _find_count(root: Path, *args: str) -> int:
    out = subprocess.run(["find", str(root), *args],
                         capture_output=True, text=True, check=True)
    return len([line for line in out.stdout.splitlines() if line.strip()])


def test_the_sequence_counter_does_not_count_the_fasta(tmp_path):
    seqs = tmp_path / "sequences"
    seqs.mkdir()
    for i in range(3):
        (seqs / f"bb_{i}.cif").write_text("x")           # a designed structure
        (seqs / f"bb_{i}.cif.fa").write_text(">x\nAC\n")  # mpnn's FASTA
    assert _find_count(seqs, "-name", "*.cif*") == 6          # the old glob
    assert _find_count(seqs, "(", "-name", "*.cif", "-o",
                       "-name", "*.cif.gz", ")") == 3          # the fixed one
    text = FOLD_SCRIPT.read_text()
    assert "-name '*.cif' -o -name '*.cif.gz'" in text
    assert "find \"$WORK/sequences\" -name '*.cif*'" not in text


def test_the_prediction_counter_does_not_count_per_sample_models(tmp_path):
    folds = tmp_path / "folds"
    for i in range(2):
        example = folds / f"ex{i}__monomer"
        example.mkdir(parents=True)
        (example / f"ex{i}__monomer_model.cif").write_text("x")
        for sample in range(5):
            sub = example / f"seed-0_sample-{sample}"
            sub.mkdir()
            (sub / f"ex{i}__monomer_model.cif").write_text("x")
    assert _find_count(folds, "-name", "*_model.cif*") == 12       # the old count
    assert _find_count(folds, "-maxdepth", "2",
                       "-name", "*_model.cif*") == 2               # one an example
    text = FOLD_SCRIPT.read_text()
    assert text.count("find \"$WORK/folds\" -maxdepth 2 -name '*_model.cif*'") == 2
    assert "find \"$WORK/folds\" -name '*_model.cif*'" not in text


# ------------------------------- campaign 5's script: what it must not lose
# The complex arm is the reason this script exists, and three things in it are
# easy to drop in an edit and silent when dropped.

def test_the_complex_script_runs_the_target_control_before_designing():
    """Campaign 4 ran it last and spent a fold budget on an arm already dead."""
    text = COMPLEX_SCRIPT.read_text()
    gate = text.index("2. target control, with and without alignments")
    design = text.index("5. design 150 backbones")
    assert gate < design, (
        "the target control must run before any design: it is the gate on the "
        "arm this campaign exists for")


def test_the_complex_script_fetches_the_alignments_before_the_target_fold():
    text = COMPLEX_SCRIPT.read_text()
    assert text.index("1b. alignments") < text.index("2. target control")
    assert "--msa-dir" in text, (
        "the target control must be folded WITH the alignments; without them "
        "it is campaign 4's control again")


def test_the_complex_script_refuses_to_fold_against_a_refused_target():
    """An interface predicted against a misfolded target says nothing, and an
    undelivered alignment must not be written up as 'alignments did not help'."""
    text = COMPLEX_SCRIPT.read_text()
    assert 'grep -q "UNINTERPRETABLE"' in text
    assert 'grep -q "NOT DELIVERED"' in text
    assert 'elif [ "$COMPLEX_OK" = 0 ]; then' in text


def test_the_complex_script_runs_both_decoys():
    text = COMPLEX_SCRIPT.read_text()
    assert "mode='scramble'" in text or 'mode="scramble"' in text
    assert "scramble_complex" in text
    assert "FAILS AS A SCREEN" in text


def test_the_complex_script_uses_the_slate_not_the_pass_gate():
    """Gating on passing is what left campaign 4's complex arm empty."""
    text = COMPLEX_SCRIPT.read_text()
    assert "complex_slate" in text and "cut_slate" in text
    assert "fold.survivors(" not in text, (
        "campaign 5 registers a slate; survivors() is campaign 4's rule and "
        "would fold nothing")


def test_the_complex_script_tells_a_crash_from_the_expected_zero():
    """A crash printing as the pre-registered zero was a real fault here."""
    text = COMPLEX_SCRIPT.read_text()
    assert "THE SLATE FAILED TO BUILD" in text
    assert text.index("THE SLATE FAILED TO BUILD") < text.index(
        "The registered floor of five best")


def test_fetch_assets_also_brings_the_alignments():
    """A target chain with no alignment is folded single-sequence in silence,
    so the alignments travel with the checkpoints rather than being fetched on
    a GPU box that may not reach the host at all."""
    text = FETCH.read_text()
    assert "fetch_msas.py" in text
    assert "--download-only" in text, (
        "the prefetch box has no campaign to crop against, and a crop one "
        "column out is worse than no crop")
    assert "--msas" in text and "--no-msas" in text
