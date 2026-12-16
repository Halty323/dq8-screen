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
import yaml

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
EXPOSED_SCRIPT = ROOT / "scripts" / "runpod_exposed.sh"
POD_SCRIPTS = (PILOT_SCRIPT, FOLD_SCRIPT, COMPLEX_SCRIPT, EXPOSED_SCRIPT)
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
    for other in (FOLD_SCRIPT, COMPLEX_SCRIPT, EXPOSED_SCRIPT):
        assert pilot == _shared_block(other), (
            f"the shared prologue has drifted between runpod_pilot.sh and "
            f"{other.name}; copy one over the other")
    assert "pick_work" in pilot and "pick_assets" in pilot
    assert "heartbeat_start" in pilot


def test_each_script_sets_its_own_campaign():
    for path, campaign in ((PILOT_SCRIPT, "campaigns/dq8-binder-pilot"),
                           (FOLD_SCRIPT, "campaigns/dq8-binder-fold"),
                           (COMPLEX_SCRIPT, "campaigns/dq8-binder-complex"),
                           (EXPOSED_SCRIPT, "campaigns/dq8-binder-exposed")):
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
    assert text.count(
        "count_files \"$WORK/folds\" -maxdepth 2 -name '*_model.cif*'") == 2
    assert "find \"$WORK/folds\" -name '*_model.cif*'" not in text


# ------------------------------- campaign 5's script: what it must not lose
# The complex arm is the reason this script exists, and three things in it are
# easy to drop in an edit and silent when dropped.

def test_the_complex_script_runs_the_target_control_before_designing():
    """Campaign 4 ran it last and spent a fold budget on an arm already dead."""
    text = COMPLEX_SCRIPT.read_text()
    gate = text.index("4c. target control, with and without alignments")
    design = text.index("5. design $WANT_BACKBONES backbones")
    assert gate < design, (
        "the target control must run before any design: it is the gate on the "
        "arm this campaign exists for")
    # The count is a variable now, so pin what it works out to: 30 x 5 = 150,
    # which is what campaign.yaml registered.
    assert "N_BATCHES=30" in text and "BATCH_SIZE=5" in text
    assert "WANT_BACKBONES=$(( N_BATCHES * BATCH_SIZE ))" in text


def test_the_complex_script_fetches_the_alignments_before_the_target_fold():
    text = COMPLEX_SCRIPT.read_text()
    assert text.index("4b. alignments") < text.index("4c. target control")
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


# ------------------- every variable is assigned before the line that reads it
# WHY THIS EXISTS. runpod_complex.sh died at 01:30 UTC on 16 December 2026 with
# `RF3_CKPT: unbound variable`, on a billing GPU pod, before a single backbone
# was designed. The cause was an ordering mistake in this repository: the target
# control was deliberately moved to run before the design step, and it was moved
# above the step that downloads the checkpoints and defines $RF3_CKPT.
#
# Nothing caught it. `bash -n` parses without executing, so `set -u` never
# fires; the campaign tests check the ORDER of the steps and were satisfied,
# because the control really did come before the design. A step can be in the
# right place relative to another step and still read a variable nothing has
# set yet.
#
# So: for every variable a pod script assigns itself, the first assignment must
# come before the first line that reads it. This is a static check over the
# text, which is the only kind available - the scripts cannot be run here.

VAR_USE = re.compile(r'\$\{([A-Z_][A-Z0-9_]*)([:}+\-=?])|\$([A-Z_][A-Z0-9_]*)')
# An assignment can follow `if`, `while`, `;`, `&&` or `(`, not only a line
# start: `if SRC="$(find_checkout)"` assigns SRC. Requiring a line start missed
# that and reported the next line's read of $SRC as unbound.
VAR_SET = re.compile(
    r'(?:^|[\s;&|(])(?:export\s+|local\s+)?([A-Z_][A-Z0-9_]*)=', re.M)
# `${VAR:-x}` `${VAR:+x}` `${VAR:=x}` `${VAR:?x}` and `${VAR+x}` cannot be
# unbound - that is what the expansion is for, and the pod scripts use it for
# every override. The WHOLE expansion is blanked, body included: in
# `${WORK:+"$WORK"}` the inner `$WORK` only expands when the outer one is set,
# so reading it as a bare use reports the script's own override idiom as a bug.
GUARDED = re.compile(r'\$\{[A-Z_][A-Z0-9_]*[:+\-=?][^{}]*\}')
# Set by the environment, by the prologue's functions, or by the shell itself.
# A use of one of these says nothing about ordering in the script's own text.
FROM_ELSEWHERE = {
    "PATH", "HOME", "PWD", "PYTHONPATH", "LD_LIBRARY_PATH", "IFS", "BASH",
    "BASH_SOURCE", "PS1", "TMPDIR", "CUDA_VISIBLE_DEVICES", "HF_HOME",
    "FOUNDRY_CHECKPOINT_DIRS", "VIRTUAL_ENV",
}


def _strip_comments(text: str) -> str:
    """Blank out comment bodies, keeping every byte offset and newline.

    These scripts are two thirds comment and the comments name the variables
    they explain, so reading them as code reports a use before every
    assignment.
    """
    out = []
    for line in text.split("\n"):
        if line.lstrip().startswith("#"):
            out.append(" " * len(line))
        else:
            out.append(line)
    return GUARDED.sub(lambda m: " " * len(m.group(0)), "\n".join(out))


def _first_set_and_use(text: str) -> list[str]:
    """Names read before anything assigns them. Empty is the passing answer."""
    text = _strip_comments(text)
    assigned: dict[str, int] = {}
    for match in VAR_SET.finditer(text):
        assigned.setdefault(match.group(1), match.start())

    offenders = []
    for match in VAR_USE.finditer(text):
        name = match.group(1) or match.group(3)
        if name in FROM_ELSEWHERE:
            continue
        if name not in assigned:
            continue          # from the environment or the prologue, not ours
        if match.start() < assigned[name]:
            line = text[:match.start()].count("\n") + 1
            offenders.append(
                f"${name} is read on line {line}, before it is assigned on "
                f"line {text[:assigned[name]].count(chr(10)) + 1}")
    return offenders


@pytest.mark.parametrize("script", [p.name for p in POD_SCRIPTS])
def test_pod_scripts_assign_every_variable_before_reading_it(script):
    path = next(p for p in POD_SCRIPTS if p.name == script)
    offenders = _first_set_and_use(path.read_text())
    assert not offenders, (
        f"{script} reads a variable it has not set yet, which under `set -u` "
        "kills the run on a billing GPU:\n  " + "\n  ".join(offenders))


def test_the_ordering_check_catches_the_fault_it_was_written_for():
    """The real failure, reconstructed: a step moved above the step that sets
    the variable it reads. A guard that cannot fail is not a guard."""
    broken = (
        'say "2. target control"\n'
        'rf3 fold ckpt_path="$RF3_CKPT" seed=$SEED\n'
        'say "4. checkpoints"\n'
        'RF3_CKPT="$CKPT_DIR/rf3.ckpt"\n'
        'SEED=20261216\n'
    )
    offenders = _first_set_and_use(broken)
    assert len(offenders) == 2
    assert any("$RF3_CKPT is read on line 2" in o for o in offenders)
    assert any("$SEED is read on line 2" in o for o in offenders)


def test_the_ordering_check_does_not_object_to_a_default():
    """`${FOLD_BUDGET_MIN:-...}` is how the scripts take an override, and it
    can never be unbound. Flagging it would make the check unusable."""
    fine = 'echo "${FOLD_BUDGET_MIN:-180}"\nFOLD_BUDGET_MIN=240\n'
    assert _first_set_and_use(fine) == []


# --------------------------------------------------------------- resuming
# A dropped wi-fi closes the terminal, the shell SIGHUPs its children, and the
# design step dies. The files survive, and rfd3's skip_existing=True means a
# re-run reuses them -- but step 5 used to abort on "no new backbones", so a
# run that had finished designing could not be resumed at all. These tests
# execute the real guard, sliced out of the real script, rather than grepping
# for words in it.

def _design_guard(path):
    """The step-5 branch, taken verbatim from the script."""
    text = path.read_text()
    start = text.index('if [ "$N_NEW" -gt 0 ]; then')
    end = text.index("\nfi\n", start) + len("\nfi\n")
    return text[start:end]


def _run_guard(tmp_path, path, n_new, n_after, want):
    harness = tmp_path / "guard.sh"
    harness.write_text(
        "set -euo pipefail\n"
        'die() { printf "FATAL: %s\\n" "$*" >&2; exit 9; }\n'
        + _count_helper(POD_SCRIPTS[0])
        + f"N_NEW={n_new}\nN_AFTER={n_after}\nWANT_BACKBONES={want}\n"
        "DESIGN_ELAPSED=1860\n"
        + _design_guard(path)
        + 'printf "MEASURED=%s\\nNOTE=%s\\n" "$DESIGN_MEASURED" '
          '"$PER_BACKBONE_NOTE"\n'
    )
    return subprocess.run(
        ["bash", str(harness)], capture_output=True, text=True)


@pytest.mark.parametrize("script,want", [("runpod_fold.sh", 100),
                                         ("runpod_complex.sh", 150),
                                         ("runpod_exposed.sh", 150)])
def test_a_design_step_that_did_work_reports_its_cost(tmp_path, script, want):
    path = next(p for p in POD_SCRIPTS if p.name == script)
    done = _run_guard(tmp_path, path, n_new=want, n_after=want, want=want)
    assert done.returncode == 0, done.stderr
    assert "MEASURED=1" in done.stdout
    # 1860 s over 150 backbones is 12.4 s each, which is what campaign 4
    # measured on an A40. The note has to carry the number, not just a word.
    assert f"NOTE={round(1860 / want, 1)} s a backbone" in done.stdout


@pytest.mark.parametrize("script,want", [("runpod_fold.sh", 100),
                                         ("runpod_complex.sh", 150),
                                         ("runpod_exposed.sh", 150)])
def test_a_full_directory_resumes_and_refuses_the_timing(tmp_path, script,
                                                         want):
    path = next(p for p in POD_SCRIPTS if p.name == script)
    done = _run_guard(tmp_path, path, n_new=0, n_after=want, want=want)
    assert done.returncode == 0, (
        f"{script} aborts instead of resuming when every backbone is already "
        f"on disk, which costs a billing pod the whole design step:\n"
        f"{done.stderr}")
    assert "RESUMING" in done.stdout
    assert "MEASURED=0" in done.stdout
    assert "not measured" in done.stdout


@pytest.mark.parametrize("script,want", [("runpod_fold.sh", 100),
                                         ("runpod_complex.sh", 150),
                                         ("runpod_exposed.sh", 150)])
def test_a_short_directory_still_dies(tmp_path, script, want):
    """The guard must keep catching the case it was written for: rfd3 skipped
    what was there and made nothing new, so it failed rather than finished.
    Carrying on would change every count in the campaign silently."""
    path = next(p for p in POD_SCRIPTS if p.name == script)
    done = _run_guard(tmp_path, path, n_new=0, n_after=want - 113 % want,
                      want=want)
    assert done.returncode == 9
    assert str(want) in done.stderr


@pytest.mark.parametrize("script", [p.name for p in POD_SCRIPTS])
def test_the_pod_scripts_tell_you_to_use_tmux(script):
    """The handoff route is a pasted script in a browser terminal, which is
    exactly where a dropped connection kills the run."""
    path = next(p for p in POD_SCRIPTS if p.name == script)
    head = path.read_text().split("set -euo pipefail")[0]
    assert "tmux new" in head and "tmux attach" in head


def test_the_fold_script_keeps_an_earlier_design_timing():
    """Discarding the whole record because design was skipped would throw away
    the fold timings the run really did measure."""
    text = FOLD_SCRIPT.read_text()
    assert "design_timing_from_an_earlier_run" in text
    block = text[text.index("prior.get('timing_measured')"):]
    block = block[:block.index('" || echo')]
    assert "record[key] = prior.get(key)" in block
    # The write must not sit under an else: that is what dropped the record.
    assert "else:\n    out.parent.mkdir" not in block


# The complex script carries each step separately, because a resumed run can
# have measured the folds and not the design, or the other way about. That is
# worth executing rather than reading: run the real block with the counters
# stubbed and look at the JSON it writes.

TIMING_STUBS = {
    "SEED": "20261216", "N_NEW": "150", "DESIGN_ELAPSED": "1860",
    "SEQ_ELAPSED": "1500", "N_SEQ": "450", "PROBE_ELAPSED": "45",
    "N_PROBED": "5", "PER_FOLD": "9", "N_TOFOLD": "445",
    "PROJECTED_MIN": "66", "FOLD_BUDGET_MIN": "240", "TARGET_ELAPSED": "79",
    "N_TARGET": "2", "PER_COMPLEX": "39.5", "COMPLEX_OK": "1",
    "FOLD_ELAPSED": "4005", "N_FOLDED": "445",
    "DESIGN_MEASURED": "1", "SEQ_MEASURED": "1", "FOLD_MEASURED": "1",
    "COMPLEX_MEASURED": "1",
}


def _run_timing_block(tmp_path, prior=None, **overrides):
    text = COMPLEX_SCRIPT.read_text()
    # Anchored on step 15: the resume branch in step 9 opens with the same
    # import, and taking that one would extract shell as if it were python.
    start = text.index("import json, pathlib", text.index('say "15. package"'))
    block = text[start:]
    block = block[:block.index('" || echo "note: could not write timing.json"')]
    out = tmp_path / "published" / "timing.json"
    if prior is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(prior))
    stubs = dict(TIMING_STUBS, **{k: str(v) for k, v in overrides.items()})
    block = re.sub(r"\$\(nvidia-smi[^)]*\)", "A40", block)
    block = block.replace("$CAMPAIGN", str(tmp_path))
    block = re.sub(r"\$([A-Z_]+)", lambda m: stubs[m.group(1)], block)
    script = tmp_path / "timing.py"
    script.write_text(block)
    done = subprocess.run([sys.executable, "-I", str(script)],
                          capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    return json.loads(out.read_text()), done.stdout


def test_a_run_that_measured_everything_records_everything(tmp_path):
    record, _ = _run_timing_block(tmp_path)
    assert record["timing_measured"] is True
    assert record["design_seconds_per_backbone"] == 12.4
    assert record["fold_seconds_per_prediction"] == 9
    assert "carried_from_an_earlier_run" not in record


def test_a_resumed_run_keeps_the_timings_it_did_not_remeasure(tmp_path):
    """The case that actually happened: the connection dropped during the
    folds, so a re-run skips design and sequences and measures only folds."""
    prior = {"backbones_generated_this_run": 150, "design_seconds": 1860,
             "design_seconds_per_backbone": 12.4, "sequence_seconds": 1500,
             "fold_seconds_per_prediction": 9, "timing_measured": True}
    record, out = _run_timing_block(
        tmp_path, prior=prior, DESIGN_MEASURED=0, SEQ_MEASURED=0,
        N_NEW=0, DESIGN_ELAPSED=3, SEQ_ELAPSED=2, FOLD_MEASURED=1,
        PER_FOLD=11, PROBE_ELAPSED=55)
    # The steps it skipped keep the earlier numbers, not the cost of skipping.
    assert record["design_seconds"] == 1860
    assert record["design_seconds_per_backbone"] == 12.4
    assert record["sequence_seconds"] == 1500
    # The step it did measure keeps THIS run's number.
    assert record["fold_seconds_per_prediction"] == 11
    assert record["steps_measured_this_run"] == {
        "design": False, "sequences": False, "folds": True, "complex": True}
    assert record["timing_measured"] is False
    assert "design_seconds" in record["carried_from_an_earlier_run"]
    assert "carried over from an earlier run" in out


def test_a_resumed_run_keeps_the_complex_fold_cost(tmp_path):
    """The one number campaign 5 produced that nothing else has: 39.5 s. The
    old code dropped the whole record when design was skipped, which would
    have taken this with it."""
    prior = {"design_seconds": 1860, "timing_measured": True,
             "complex_fold_seconds_each": 39.5, "target_control_seconds": 79}
    # Design skipped, the complex still folded: this run's 39.5 stands.
    record, _ = _run_timing_block(tmp_path, prior=prior, DESIGN_MEASURED=0,
                                  N_NEW=0, DESIGN_ELAPSED=3)
    assert record["complex_fold_seconds_each"] == 39.5
    assert record["target_control_predictions"] == 2

    # And the case that would have destroyed it: a resume where rf3 skipped
    # both target folds, so the elapsed time is the cost of skipping them.
    later = tmp_path / "again"
    later.mkdir()
    record, _ = _run_timing_block(later, prior=prior, COMPLEX_MEASURED=0,
                                  PER_COMPLEX=2.5, TARGET_ELAPSED=5)
    assert record["complex_fold_seconds_each"] == 39.5, (
        "a resumed run overwrote the only complex-fold measurement this "
        "project has with the speed of skipping two files")
    assert record["target_control_seconds"] == 79


def test_a_resumed_run_with_nothing_to_carry_still_writes(tmp_path):
    """No prior file at all: the record must still be written, with the
    unmeasured steps left as they came out rather than silently dropped."""
    record, _ = _run_timing_block(tmp_path, DESIGN_MEASURED=0, N_NEW=0,
                                  DESIGN_ELAPSED=3)
    assert record["design_seconds_per_backbone"] is None
    assert record["timing_measured"] is False


def test_the_fold_probe_counts_only_new_predictions():
    """With 445 predictions already in the directory, counting all of them as
    the probe measures a fold at zero seconds and writes that into the
    campaign's own cost record."""
    text = COMPLEX_SCRIPT.read_text()
    before = text.index("N_FOLDED_BEFORE=")
    after = text.index("N_PROBE_AFTER=")
    probe = text.index('inputs="$WORK/fold_probe.json"')
    assert before < probe < after, (
        "the before-count has to be taken before the probe runs and the "
        "after-count after it")
    assert "N_PROBED=$(( N_PROBE_AFTER - N_FOLDED_BEFORE ))" in text


def test_the_sequence_step_reuses_sequences_already_on_disk():
    """mpnn has no skip_existing. Re-deriving 450 sequences is 25 minutes of
    billing GPU for answers the registered seed makes identical."""
    text = COMPLEX_SCRIPT.read_text()
    loop = text.index('for cif in "$WORK"/designs/*.cif')
    call = text.index("if mpnn --model_type protein_mpnn", loop)
    guard = text.index("SEQ_SKIPPED=$(( SEQ_SKIPPED + 1 ))", loop)
    assert loop < guard < call, (
        "the skip has to come before the mpnn call, not after it")
    # And a run where everything was reused must not read as a failure.
    assert "[ $(( SEQ_OK + SEQ_SKIPPED )) -gt 0 ] || die" in text


# Campaign 4's published output is the authority on what mpnn names its
# files, and the skip is only safe if it matches those names exactly.
MPNN_NAMES = Path(__file__).resolve().parents[1] / (
    "campaigns/dq8-binder-fold/published/sequences")


@pytest.mark.skipif(not MPNN_NAMES.is_dir(), reason="artefacts not present")
def test_the_skip_marker_matches_what_mpnn_really_wrote(tmp_path):
    """X.cif.gz in gives X.cif.fa and X.cif_b{N}_d0.cif.gz out. Read off a real
    run rather than taken from memory, which had it as <name>.cif.fa for every
    input and would have been wrong about the .gz."""
    fastas = sorted(MPNN_NAMES.glob("*.fa"))
    assert fastas, "campaign 4 published no FASTA to check against"
    stem = fastas[0].name[: -len(".fa")]
    assert stem.endswith(".cif")
    batches = sorted(MPNN_NAMES.glob(stem + "_b*_d0.cif.gz"))
    assert len(batches) >= 3, (
        "the skip requires three structures a backbone; campaign 4 wrote "
        f"{len(batches)} for {stem}")

    # The exact-match requirement, on the real names: backbone 1 finished must
    # not mark backbone 10 as done, nor the other way about.
    seqs = tmp_path / "sequences"
    seqs.mkdir()
    # A collision pair in the real shape: campaign 5 names a backbone
    # designs_<campaign>_<batch>_model_<n>.cif, and batch 1 is a prefix of
    # batch 10. Both names are built from the real one so the test moves with
    # the naming rather than hard-coding it.
    pending = stem.replace("_0_model_", "_1_model_", 1)
    done = stem.replace("_0_model_", "_10_model_", 1)
    assert pending != stem and done != pending
    # A naive skip globbing the batch stem WOULD collide; matching the whole
    # base, which is what the script does, cannot.
    batch_stem = pending[: pending.index("_model_")]
    assert done.startswith(batch_stem)
    assert not done.startswith(pending[: -len(".cif")])
    (seqs / f"{done}.fa").write_text(">x\nMKV\n")
    for b in range(3):
        (seqs / f"{done}_b{b}_d0.cif.gz").write_bytes(b"x")
    script = tmp_path / "skip.sh"
    script.write_text(
        "set -euo pipefail\n"
        f'WORK="{tmp_path}"\n'
        f'for SEQ_BASE in "{done}" "{pending}"; do\n'
        '  SEQ_WRITTEN=$(find "$WORK/sequences" -maxdepth 1 '
        '-name "${SEQ_BASE}_b*_d0.cif.gz" -size +0c 2>/dev/null | wc -l)\n'
        '  if [ -s "$WORK/sequences/$SEQ_BASE.fa" ] '
        '&& [ "$SEQ_WRITTEN" -ge 3 ]; then echo "SKIP $SEQ_BASE";'
        ' else echo "RUN $SEQ_BASE"; fi\n'
        "done\n")
    out = subprocess.run(["bash", str(script)], capture_output=True,
                         text=True).stdout
    assert f"SKIP {done}" in out
    assert f"RUN {pending}" in out, (
        "an unfinished backbone was marked done by a finished one whose name "
        "it is a prefix of")


def _step6(path):
    """Step 6's skip logic, taken verbatim from the script."""
    text = path.read_text()
    start = text.index('if [ "${SKIP_SEQUENCES:-0}" = "1" ]; then')
    end = text.index("SEQ_ELAPSED=$(( $(date +%s) - SEQ_T0 ))", start)
    return text[start:end]


def _run_step6(tmp_path, skip, designs=3, complete=0, half_done=0):
    """complete: backbones with a FASTA and all three structures.
    half_done: backbones with a FASTA but only one structure."""
    work = tmp_path / "work"
    seqs = work / "sequences"
    seqs.mkdir(parents=True)
    (work / "designs").mkdir()
    for i in range(designs):
        (work / "designs" / f"d{i}.cif.gz").write_bytes(b"x")
    for i in range(complete):
        (seqs / f"d{i}.cif.fa").write_text(">x\nMKV\n")
        for b in range(3):
            (seqs / f"d{i}.cif_b{b}_d0.cif.gz").write_bytes(b"x")
    for i in range(complete, complete + half_done):
        (seqs / f"d{i}.cif.fa").write_text(">x\nMKV\n")
        (seqs / f"d{i}.cif_b0_d0.cif.gz").write_bytes(b"x")
    harness = tmp_path / "step6.sh"
    harness.write_text(
        "set -euo pipefail\n"
        'die() { printf "FATAL: %s\\n" "$*" >&2; exit 9; }\n'
        + _count_helper(POD_SCRIPTS[0])
        + 'mpnn() { echo "MPNN RAN $*"; }\n'
        f'WORK="{work}"\nSEQ_OK=0\nSEQ_SKIPPED=0\nSEQ_T0=$(date +%s)\n'
        f'MPNN_CKPT=/dev/null\nSEED=1\nSKIP_SEQUENCES={skip}\n'
        + _step6(path=COMPLEX_SCRIPT)
        + 'printf "OK=%s SKIPPED=%s\\n" "$SEQ_OK" "$SEQ_SKIPPED"\n')
    return subprocess.run(["bash", str(harness)], capture_output=True,
                          text=True)


def test_skip_sequences_runs_no_mpnn_at_all(tmp_path):
    """The override Nikita asked for: the per-backbone inference can be wrong
    about someone else's directory, and being wrong costs 25 minutes."""
    done = _run_step6(tmp_path, skip=1, complete=3)
    assert done.returncode == 0, done.stderr
    assert "MPNN RAN" not in done.stdout
    assert "SKIP_SEQUENCES=1: taking what is in" in done.stdout
    assert "SKIPPED=9" in done.stdout   # 9 structures for 3 backbones


def test_skip_sequences_refuses_an_empty_directory(tmp_path):
    """Skipping into an empty directory would fold nothing and tar up a result
    that looks finished. This is also what a wrong WORK looks like."""
    done = _run_step6(tmp_path, skip=1)
    assert done.returncode == 9
    assert "holds no" in done.stderr
    assert "WORK points somewhere else" in done.stderr


def test_without_the_override_mpnn_still_runs(tmp_path):
    """The flag must be opt-in: a normal run has to design sequences."""
    done = _run_step6(tmp_path, skip=0)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("MPNN RAN") == 3
    assert "SKIPPED=0" in done.stdout


def test_the_per_backbone_skip_still_works_without_the_override(tmp_path):
    """Two of three backbones finished; only the third should be designed."""
    done = _run_step6(tmp_path, skip=0, complete=2)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("MPNN RAN") == 1
    assert "SKIPPED=2" in done.stdout


def test_a_backbone_interrupted_part_way_is_designed_again(tmp_path):
    """A FASTA with only one of its three structures means mpnn was killed
    mid-write. Counting that as done would silently shrink the sequence set."""
    done = _run_step6(tmp_path, skip=0, complete=1, half_done=2)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("MPNN RAN") == 2
    assert "SKIPPED=1" in done.stdout


# ------------------------------------------------ campaign 6's two arms
#
# The campaign's whole content is a comparison between two arms that differ in
# one key. Everything that could quietly make that untrue is checked here
# against the script's own text, because the script runs on a box this
# repository never sees and every mistake in it is paid for by the hour.

def test_the_exposed_script_designs_both_arms_separately():
    """Two invocations, not one inputs file with two top-level keys. How rfd3
    divides n_batches across several names is stated nowhere in the package, and
    guessing would either halve the experiment or double the bill."""
    text = EXPOSED_SCRIPT.read_text()
    assert 'ARMS="baseline exposed"' in text
    assert "for ARM in $ARMS; do" in text
    assert 'inputs="$ARM_INPUTS"' in text
    assert 'inputs="$WORK/designs.json"' not in text, (
        "the single-arm inputs file is still being designed from; that would "
        "be a third, unregistered arm")
    # Exactly one invocation, written once and run per arm; two copies would
    # drift. Counted on the indented call rather than the words, which also
    # appear in a comment about torchvision and in the failure message.
    assert text.count("\n  rfd3 design \\\n") == 1, (
        "the design call is written once and run per arm; two copies would "
        "drift")


def test_the_two_arms_have_their_own_registered_seeds():
    """Different seeds, and neither is campaign 5's 20261216: the arms are
    independent samples, and the baseline must not be a partial replay of an
    earlier campaign."""
    text = EXPOSED_SCRIPT.read_text()
    assert "SEED_baseline=20261220" in text
    assert "SEED_exposed=20261221" in text
    spec = yaml.safe_load(
        (ROOT / "campaigns" / "dq8-binder-exposed" / "campaign.yaml").read_text())
    registered = {a["id"]: a["seed"] for a in spec["design"]["arms"]}
    assert registered == {"baseline": 20261220, "exposed": 20261221}
    assert 20261216 not in registered.values()
    for arm, seed in registered.items():
        assert f"SEED_{arm}={seed}" in text, (
            f"the script's seed for {arm} does not match campaign.yaml")


def test_the_exposed_script_checks_both_arms_filled_before_going_on():
    """A total of 150 says nothing about the comparison: 150 from one arm and
    none from the other passes a total check and leaves the campaign with no
    control."""
    text = EXPOSED_SCRIPT.read_text()
    assert 'N_ARM=$(count_files "$WORK/designs"' in text
    assert '[ "$N_ARM" -ge "$PER_ARM" ]' in text
    assert "unequal or short arm" in text


def test_the_exposed_script_runs_the_arm_input_control_before_the_gpu_work():
    """The static control the campaign registers, on the box about to spend the
    money rather than only in this suite."""
    text = EXPOSED_SCRIPT.read_text()
    assert "ARM INPUT CONTROL PASSED" in text
    assert (text.index("ARM INPUT CONTROL PASSED")
            < text.index("\n  rfd3 design \\\n"))
    assert "differ in more than select_exposed" in text


def test_the_exposed_script_still_runs_the_target_control_before_designing():
    """Campaign 5's ordering, kept: the control that can refuse the complex arm
    runs before any design, because campaign 4 ran it last and spent a fold
    budget on an arm that was already dead."""
    text = EXPOSED_SCRIPT.read_text()
    assert text.index('say "4c. target control') < text.index('say "5. design')


def test_the_exposed_script_and_the_campaign_agree_on_the_arm_counts():
    text = EXPOSED_SCRIPT.read_text()
    spec = yaml.safe_load(
        (ROOT / "campaigns" / "dq8-binder-exposed" / "campaign.yaml").read_text())
    arms = spec["design"]["arms"]
    assert {a["backbones"] for a in arms} == {75}
    assert {a["n_batches"] for a in arms} == {15}
    assert sum(a["backbones"] for a in arms) == spec["design"]["backbones"] == 150
    assert "N_BATCHES=15" in text and "BATCH_SIZE=5" in text
    assert "PER_ARM=$(( N_BATCHES * BATCH_SIZE ))" in text
    assert "WANT_BACKBONES=$(( PER_ARM * 2 ))" in text


# ---------------------------------------------------------------------------
# Counting files that are not there.
#
# 16 Dec 2026: campaign 6's run stopped dead on a billing pod, twice, straight
# after step 4c printed its input summary - no error, no heartbeat, nothing on
# the GPU. rf3 had never been reached. `find` exits 1 on a directory that does
# not exist; under `set -o pipefail` that becomes the pipeline's status, the
# assignment fails, and `set -e` ends the script. The `2>/dev/null` on that
# line did not save it, it only removed the one clue. `folds_target` is the
# only counted directory that nothing creates in advance, which is why this
# fired there and nowhere else.
#
# These tests execute the real helper and the real counting lines, sliced out
# of the real scripts.

def _count_helper(path: Path) -> str:
    text = path.read_text()
    start = text.index("count_files() {")
    end = text.index("\n}\n", start) + len("\n}\n")
    return text[start:end]


def _count_line(path: Path, name: str) -> str:
    """The script's own assignment for one counter, verbatim."""
    text = path.read_text()
    start = text.index(f"\n{name}=$(count_files ") + 1
    return text[start:text.index("\n", start) + 1]


def _run_count(tmp_path, body: str) -> subprocess.CompletedProcess:
    harness = tmp_path / "count.sh"
    harness.write_text("set -euo pipefail\n" + body)
    return subprocess.run(["bash", str(harness)], capture_output=True,
                          text=True)


@pytest.mark.parametrize("script", [p.name for p in POD_SCRIPTS])
def test_every_pod_script_carries_the_same_safe_counter(script):
    path = next(p for p in POD_SCRIPTS if p.name == script)
    pilot = _count_helper(POD_SCRIPTS[0])
    assert _count_helper(path) == pilot, (
        f"{script}'s count_files has drifted from runpod_pilot.sh's")


@pytest.mark.parametrize("script", [p.name for p in POD_SCRIPTS])
def test_counting_a_missing_directory_returns_zero(tmp_path, script):
    path = next(p for p in POD_SCRIPTS if p.name == script)
    done = _run_count(tmp_path, _count_helper(path) + (
        f'N=$(count_files "{tmp_path}/not-here" -maxdepth 2 '
        f"-name '*_model.cif*')\n"
        'printf "N=%s\\n" "$N"\n'))
    assert done.returncode == 0, (
        f"{script} still dies when it counts a directory that does not "
        f"exist yet:\n{done.stderr}")
    assert "N=0" in done.stdout


@pytest.mark.parametrize("script", [p.name for p in POD_SCRIPTS])
def test_counting_a_real_directory_counts_its_files(tmp_path, script):
    path = next(p for p in POD_SCRIPTS if p.name == script)
    d = tmp_path / "folds"
    (d / "a").mkdir(parents=True)
    (d / "a" / "x_model.cif").write_text("x")
    (d / "a" / "y_model.cif.gz").write_bytes(b"y")
    (d / "a" / "ignore.json").write_text("{}")
    done = _run_count(tmp_path, _count_helper(path) + (
        f'N=$(count_files "{d}" -maxdepth 2 -name \'*_model.cif*\')\n'
        'printf "N=%s\\n" "$N"\n'))
    assert done.returncode == 0, done.stderr
    assert "N=2" in done.stdout, (
        f"{script}'s counter miscounts a directory that does exist: "
        f"{done.stdout}")


@pytest.mark.parametrize("script", ["runpod_complex.sh", "runpod_exposed.sh"])
def test_the_real_target_count_runs_before_the_directory_exists(tmp_path,
                                                                script):
    """The exact line the pod died on, with the directory absent, which is
    the state every first run is in: nothing creates folds_target."""
    path = next(p for p in POD_SCRIPTS if p.name == script)
    body = (_count_helper(path)
            + f'WORK="{tmp_path}/work"\nmkdir -p "$WORK"\n'
            + _count_line(path, "N_TARGET_BEFORE")
            + 'printf "BEFORE=%s\\n" "$N_TARGET_BEFORE"\n')
    done = _run_count(tmp_path, body)
    assert done.returncode == 0, (
        f"{script} still stops at the target-fold count on a first run:\n"
        f"{done.stderr}")
    assert "BEFORE=0" in done.stdout


def test_the_old_form_really_did_kill_the_script(tmp_path):
    """Without this the tests above could pass for the wrong reason. The
    pattern they replaced has to be shown to fail, including with the
    `2>/dev/null` that was believed to make it safe."""
    for suffix in ["2>/dev/null | wc -l", "| wc -l"]:
        done = _run_count(tmp_path, (
            'echo reached\n'
            f'N=$(find "{tmp_path}/not-here" -maxdepth 2 '
            f"-name '*.cif' {suffix})\n"
            'echo survived\n'))
        assert done.returncode != 0 and "survived" not in done.stdout, (
            f"`find ... {suffix}` no longer fails on a missing directory, so "
            f"these tests are not testing anything")


@pytest.mark.parametrize("script", [p.name for p in POD_SCRIPTS])
def test_no_pod_script_counts_with_a_bare_find(script):
    path = next(p for p in POD_SCRIPTS if p.name == script)
    text = re.sub(r"#.*", "", path.read_text())
    bad = re.findall(r'\$\(\s*find\b.*?\|\s*wc -l\s*\)', text, re.S)
    assert not bad, (
        f"{script} counts files with a bare `find | wc -l`, which ends the "
        f"script under `set -o pipefail` when the directory is not there "
        f"yet; use count_files: {bad}")
