#!/usr/bin/env bash
# dq8-binder-pilot: ten RFdiffusion3 backbones at the DQ8 TCR footprint.
#
# Paste this into a rented GPU box (RTX 4090 / 24 GB is plenty) and run it.
# It installs everything, runs the pilot, scores the designs and leaves one
# tarball to bring home. Nothing here is interactive.
#
#   bash scripts/runpod_pilot.sh      # from a dq8-screen checkout
#   bash runpod_pilot.sh              # from anywhere; clones one for itself
#
# No arguments and no environment variables. It works out where it is: if it
# can find a dq8-screen checkout - its own, or one in the current directory -
# it uses that, and only clones when there is none. Everything it writes goes
# in ./dq8-pilot under wherever you ran it.
#
# RUN scripts/fetch_assets.sh FIRST, somewhere cheap. It puts the 5.7 GB of
# checkpoints and the pip wheels on a volume, and this script finds them and
# skips both downloads - which is most of the wall clock of a first run, all of
# it spent with the GPU idle and billing.
#
#   (on a CPU pod)  bash fetch_assets.sh /workspace
#   (on the GPU)    bash runpod_pilot.sh
#
# RUN IT INSIDE tmux. The pod web terminal and an ssh session both SIGHUP
# their children when the connection drops, and the design step goes with
# them. `apt-get install -y tmux` if the image has none.
#   tmux new -s run      # then start this script; Ctrl-b then d detaches
#   tmux attach -t run   # after a dropped wi-fi, from any new terminal
# Resuming is cheap either way: every rfd3 and rf3 call passes
# skip_existing=true, so backbones, sequences and predictions already on
# disk are reused rather than redone.
#
# Override if you want to: WORK=/some/dir, CKPT_DIR=/some/dir (checkpoints are
# 2.7 GB, so pointing this at a volume you keep saves re-downloading them),
# DQ8_ASSETS=/path/to/dq8-assets, DQ8_REPO=/path/to/checkout, REPO=<git url>.
#
# What it needs: an NVIDIA GPU with CUDA 12.x, Python 3.12+, ~60 GB of disk,
# and outbound access to pypi.org, github.com and files.ipd.uw.edu.
#
# What it produces: pilot-results.tar.gz in the working directory it prints on
# startup, containing the designs, the scores, and timing.json with the
# measured cost per backbone - which is the pilot's actual purpose.
#
# This script is deliberately loud and fails early. It has never been run
# against a real GPU, because the container it was written in has none, so
# every step checks itself rather than assuming the previous one worked.

set -euo pipefail

REPO="${REPO:-https://github.com/Halty323/dq8-screen.git}"
CAMPAIGN="campaigns/dq8-binder-pilot"
# Each campaign gets its own working directory. Sharing one would let a
# previous campaign's backbones sit in ./designs, where this run would
# count them, score them and fold them as if it had made them.
WORK_SUBDIR="dq8-pilot"

# >>> SHARED PROLOGUE: keep byte-identical with runpod_fold.sh.
# tests/test_assets.py fails if the two ever drift apart. Both scripts have
# to carry it rather than source it, because both run before any checkout of
# this repository exists. Everything campaign-specific is a variable set
# above it ($CAMPAIGN) or a step below it.
say() { printf '\n=== %s ===\n' "$*"; }
die() { printf '\nFAILED: %s\n' "$*" >&2; exit 1; }

count_files() {
  # A count of files that are not there is 0, not an error. `find` exits 1 on a
  # directory that does not exist, and under `set -o pipefail` that failure
  # becomes the pipeline's, so the assignment fails and `set -e` kills the
  # script - with NO message at all wherever stderr went to /dev/null. That is
  # what stopped a billing pod twice on 16 Dec 2026, at `folds_target`, the one
  # counted directory nothing creates in advance. It read exactly like rf3
  # dying on the card, and rf3 had not been reached.
  local dir="$1"; shift
  [ -d "$dir" ] || { printf '0\n'; return 0; }
  { find "$dir" "$@" 2>/dev/null || true; } | wc -l
}

# A heartbeat for the long steps. pip shows a real byte-level bar while it is
# downloading, but "Installing collected packages" is minutes of silence, and
# silence on a box that bills by the hour is indistinguishable from a hang.
# This prints elapsed time and the growing size of site-packages, which is
# actual progress rather than a spinner.
_HB_PID=""
heartbeat_start() {
  local label="$1" site base
  # Where pip will actually put things. On Debian/Ubuntu this is the
  # dist-packages directory, which is what the pod uses.
  site=$(python3 -c "import sysconfig; print(sysconfig.get_paths()['purelib'])" 2>/dev/null || echo "")
  # -L follows symlinks. On Ubuntu site-packages IS a symlink to dist-packages,
  # and `du` without -L measures the link itself and reports 0 forever.
  base=$(du -shL "$site" 2>/dev/null | cut -f1)
  (
    t0=$(date +%s)
    while :; do
      sleep 30
      e=$(( $(date +%s) - t0 ))
      sz=$(du -shL "$site" 2>/dev/null | cut -f1)
      # Report the size only once it has actually grown. If pip is installing
      # somewhere else - a venv, a user site - this stays unchanged, and a
      # constant number would read as "stuck" when nothing is wrong.
      if [ -n "$sz" ] && [ "$sz" != "$base" ]; then
        printf '    ... %s: %dm%02ds elapsed, %s in %s\n' \
          "$label" $((e / 60)) $((e % 60)) "$sz" "$site"
      else
        printf '    ... %s: %dm%02ds elapsed\n' "$label" $((e / 60)) $((e % 60))
      fi
    done
  ) &
  _HB_PID=$!
}
heartbeat_stop() {
  [ -n "$_HB_PID" ] || return 0
  kill "$_HB_PID" 2>/dev/null || true
  wait "$_HB_PID" 2>/dev/null || true
  _HB_PID=""
}
# Only ever kills the heartbeat this script started.
trap heartbeat_stop EXIT

# Where you ran this from. Captured before anything cd's.
START_PWD="$PWD"

# Pick a working directory whose filesystem supports chmod. A RunPod network
# volume mounted at /workspace often does not: `git clone` then dies with
# "chmod on .git/config.lock failed: Operation not permitted", because git
# chmods every file it writes. So prefer where you ran from, but probe rather
# than assume, and fall back rather than fail. $WORK still wins if it is set
# and usable.
pick_work() {
  local cand probe
  for cand in ${WORK:+"$WORK"} "$START_PWD/$WORK_SUBDIR" \
              "/root/$WORK_SUBDIR" "/tmp/$WORK_SUBDIR"; do
    mkdir -p "$cand" 2>/dev/null || continue
    probe="$cand/.chmod-probe"
    if : >"$probe" 2>/dev/null && chmod 600 "$probe" 2>/dev/null; then
      rm -f "$probe"
      printf '%s' "$cand"
      return 0
    fi
    rm -f "$probe" 2>/dev/null || true
    printf 'note: %s cannot chmod; trying the next location\n' "$cand" >&2
  done
  return 1
}
WORK="$(pick_work)" || die "no writable directory that supports chmod."

# Anything scripts/fetch_assets.sh already downloaded. Prefetching the 5.7 GB
# of checkpoints and the 3-4 GB of wheels onto a volume from a CPU-only box
# means the GPU does not bill while they arrive, which is most of the wall
# clock of a first run. If a dq8-assets directory is lying around, use it.
pick_assets() {
  local cand
  for cand in ${DQ8_ASSETS:+"$DQ8_ASSETS"} "$START_PWD/dq8-assets" \
              /workspace/dq8-assets "$HOME/dq8-assets"; do
    [ -d "$cand" ] && { printf '%s' "$cand"; return 0; }
  done
  return 1
}
ASSETS="$(pick_assets || true)"
if [ -n "$ASSETS" ]; then
  echo "prefetched assets: $ASSETS"
  CKPT_DIR="${CKPT_DIR:-$ASSETS/checkpoints}"
  WHEEL_DIR="$ASSETS/wheels"
else
  CKPT_DIR="${CKPT_DIR:-$WORK/checkpoints}"
  WHEEL_DIR=""
fi
echo "working directory: $WORK"
echo "checkpoints:       $CKPT_DIR"

# ----------------------------------------------------------------- 0. checks
say "0. environment"
command -v nvidia-smi >/dev/null || die "no nvidia-smi: this box has no NVIDIA GPU."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  || die "nvidia-smi failed"
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
[ "$VRAM_MB" -ge 15000 ] || die "only ${VRAM_MB} MB of VRAM; need at least ~16 GB."
PYV=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
python3 -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3,12) else 1)' \
  || die "Python $PYV; rc-foundry needs 3.12 or newer."
FREE_GB=$(df -BG --output=avail "$WORK" | tail -1 | tr -d ' G')
echo "python $PYV, ${VRAM_MB} MB VRAM, ${FREE_GB}G free on $WORK"
[ "${FREE_GB:-0}" -ge 20 ] || die "only ${FREE_GB}G free on $WORK; the weights alone need ~15 G."

# ------------------------------------------------------------- 1. the code
say "1. dq8-screen"

# Use a checkout that is already here rather than cloning a second copy beside
# it. A directory counts as one when it holds this campaign and the package.
# Deliberately NOT pulled: whatever is checked out is what you asked to run,
# and bash reads a script as it executes it, so updating the file mid-run is a
# way to have it misread. Pull before you start if you want the latest.
is_checkout() {
  [ -f "$1/$CAMPAIGN/campaign.yaml" ] && [ -f "$1/src/dq8screen/design.py" ]
}
find_checkout() {
  local here cand
  # The directory holding this script, when it was run as a file rather than
  # pasted into a shell.
  here=""
  if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
    here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)" || here=""
  fi
  for cand in ${DQ8_REPO:+"$DQ8_REPO"} ${here:+"$here"} "$START_PWD" \
              "$START_PWD/dq8-screen" "$WORK/dq8-screen"; do
    if is_checkout "$cand"; then printf '%s' "$cand"; return 0; fi
  done
  return 1
}

if SRC="$(find_checkout)"; then
  echo "using the checkout at $SRC"
else
  SRC="$WORK/dq8-screen"
  echo "no checkout found; cloning into $SRC"
  git clone --depth 1 "$REPO" "$SRC" || die "git clone failed"
  is_checkout "$SRC" || die "$SRC does not contain $CAMPAIGN/campaign.yaml"
fi
git -C "$SRC" --no-pager log --oneline -1 || true
cd "$SRC"
python3 -m pip install -q --upgrade pip
# Scoring needs numpy and pyyaml only; no rdkit, no meeko, no licence.
python3 -m pip install -q numpy pyyaml

# ------------------------------------------------- 2. target, contig, hotspots
# Done here rather than typed by hand so the design target is defined by the
# repository and hashed into the campaign id.
say "2. prepare the target"
PYTHONPATH=src python3 -c "
import sys; sys.path.insert(0,'src')
from dq8screen import design
m = design.prepare('$CAMPAIGN/campaign.yaml')
print('campaign :', m['campaign_id'])
print('target   :', m['target_residue_total'], 'residues', m['target_residues'])
print('tokens   :', m['tokens_at_max_binder'], 'at the longest binder')
print('contig   :', m['contig'])
print('hotspots :', len(m['hotspots']))
" || die "design-prepare failed"

cp "$SRC/$CAMPAIGN/_work/target.pdb" "$SRC/$CAMPAIGN/_work/designs.json" "$WORK/"
cd "$WORK"

# --------------------------------------------------------- 3. RFdiffusion3
say "3. install RFdiffusion3 (this is the slow part, ~5-10 min)"
echo "about 3-4 GB of wheels, most of it torch. pip prints a bar per download;"
echo "the quiet stretch afterwards is it unpacking them."
PIP_T0=$(date +%s)

# If fetch_assets.sh put a wheelhouse on the volume, install from it instead of
# from the network - but only if it was built on a matching interpreter. pip
# resolves wheels for the python that ran it, so a set fetched under 3.11 is
# useless to a pod running 3.12, and installing it would fail several minutes
# in. Check first, and fall back to the network rather than stopping: a
# mismatched wheelhouse should cost nothing but the download it was meant to
# save.
USE_WHEELS=0
if [ -n "$WHEEL_DIR" ] && [ -f "$WHEEL_DIR/ENVIRONMENT.txt" ]; then
  W_PY=$(sed -n 's/^python_minor=//p' "$WHEEL_DIR/ENVIRONMENT.txt")
  W_PLAT=$(sed -n 's/^platform=//p' "$WHEEL_DIR/ENVIRONMENT.txt")
  HERE_PLAT=$(python3 -c 'import sysconfig; print(sysconfig.get_platform())')
  if [ "$W_PY" = "$PYV" ] && [ "$W_PLAT" = "$HERE_PLAT" ]; then
    echo "using the prefetched wheels in $WHEEL_DIR (python $W_PY, $W_PLAT)"
    USE_WHEELS=1
  else
    echo "NOT using $WHEEL_DIR: built for python $W_PY on $W_PLAT,"
    echo "this box is python $PYV on $HERE_PLAT. Installing from the network."
  fi
fi

heartbeat_start "installing"
# Deliberately NOT -q, and not piped: pip only draws its progress bars to a
# terminal, so a pipe to tee or grep would silently turn them back off.
if [ "$USE_WHEELS" = 1 ]; then
  python3 -m pip install --progress-bar on --no-index \
      --find-links "$WHEEL_DIR" "rc-foundry[rfd3]" \
    || {
      echo "offline install from $WHEEL_DIR failed; falling back to the network"
      python3 -m pip install --progress-bar on "rc-foundry[rfd3]" \
        || { heartbeat_stop; die "pip install rc-foundry failed"; }
    }
else
  python3 -m pip install --progress-bar on "rc-foundry[rfd3]" \
    || { heartbeat_stop; die "pip install rc-foundry failed"; }
fi
heartbeat_stop
PIP_ELAPSED=$(( $(date +%s) - PIP_T0 ))
printf 'install finished in %dm%02ds\n' $((PIP_ELAPSED / 60)) $((PIP_ELAPSED % 60))
python3 -c 'import torch; assert torch.cuda.is_available(), "torch cannot see the GPU"; \
print("torch", torch.__version__, "| cuda", torch.version.cuda, "|", torch.cuda.get_device_name(0))' \
  || die "torch is installed but cannot use the GPU. Wrong CUDA build?"

# rc-foundry needs torch >= 2.11. A rented box usually ships an older torch
# with a torchvision compiled against it, and pip upgrades torch without
# touching torchvision. The broken torchvision then fails to import halfway
# through, and because torchmetrics imports it from inside lightning, the
# failure surfaces as "partially initialized module 'torchvision' has no
# attribute 'extension'" during `rfd3 design` - nothing to do with rfd3.
#
# Nothing in this pipeline uses torchvision: rc-foundry does not depend on it
# and torchmetrics only touches it when it is importable. So remove it rather
# than spend several more GB matching its version.
if python3 -c 'import torchvision' 2>/dev/null; then
  echo "torchvision imports cleanly; leaving it in place"
elif python3 -c 'import importlib.util,sys; sys.exit(0 if importlib.util.find_spec("torchvision") else 1)'; then
  echo "torchvision is installed but broken against this torch; removing it"
  python3 -m pip uninstall -y -q torchvision torchaudio || true
  python3 -c 'import importlib.util,sys; sys.exit(1 if importlib.util.find_spec("torchvision") else 0)' \
    || die "could not remove the broken torchvision"
fi
python3 -c 'import lightning' || die "lightning cannot be imported; see the traceback above"

# <<< SHARED PROLOGUE
say "4. download checkpoints (~several GB, from files.ipd.uw.edu)"
mkdir -p "$CKPT_DIR"
# Both tools look in $FOUNDRY_CHECKPOINT_DIRS before ~/.foundry/checkpoints, so
# exporting it is what lets them find these without being told a path each time.
# Note rfd3's own `ckpt_path` wants a FILE, not a directory - passing the
# directory there is a silent way to lose an afternoon.
export FOUNDRY_CHECKPOINT_DIRS="$CKPT_DIR"

# If scripts/fetch_assets.sh already put them here, and they verify, there is
# nothing to download. Check before calling `foundry install` rather than
# after: `foundry install` on a full directory is harmless but still reaches
# out to the network for each file, and on a 2.7 GB file "harmless" is a
# minute of GPU time for no reason.
VERIFY="$SRC/scripts/verify_checkpoints.py"
HAVE_ALL=0
if [ -f "$VERIFY" ] && python3 "$VERIFY" "$CKPT_DIR" rfd3 proteinmpnn; then
  echo "checkpoints are already here and match the server; skipping the download"
  HAVE_ALL=1
fi

if [ "$HAVE_ALL" = 0 ]; then
  # The registered checkpoint name is "proteinmpnn", not "mpnn" - "mpnn" is only
  # the console script. `foundry install --help` says "mpnn", and is wrong.
  heartbeat_start "downloading checkpoints"
  foundry install rfd3 proteinmpnn --checkpoint-dir "$CKPT_DIR" \
    || { heartbeat_stop; die "checkpoint download failed"; }
  heartbeat_stop
fi
ls -lh "$CKPT_DIR" || die "checkpoint directory is empty"

# `foundry install` decides a checkpoint is present by asking whether the file
# exists. It never checks the size, and every RegisteredCheckpoint carries
# sha256=None, so nothing is verified. An interrupted download leaves a stub it
# skips forever while printing "Installation complete!". Seen for real: a 27 MB
# rfd3_latest.ckpt in place of 2.7 GB, which then kills step 5 with no useful
# message, after the GPU is rented and the environment is built.
#
# So compare what is on disk with what the server says, and if it disagrees,
# download it again - once. A second failure is not a flaky connection.
if [ "$HAVE_ALL" = 1 ]; then
  : # already verified above; nothing was downloaded, so nothing to re-check
elif [ ! -f "$VERIFY" ]; then
  echo "note: $VERIFY not found, skipping the size check"
elif ! python3 "$VERIFY" "$CKPT_DIR" rfd3 proteinmpnn; then
  echo "re-downloading the checkpoints that did not verify"
  heartbeat_start "downloading checkpoints"
  foundry install rfd3 proteinmpnn --force --checkpoint-dir "$CKPT_DIR" \
    || { heartbeat_stop; die "checkpoint re-download failed"; }
  heartbeat_stop
  python3 "$VERIFY" "$CKPT_DIR" rfd3 proteinmpnn \
    || die "checkpoints still do not match the server after re-downloading."
fi

# ------------------------------------------------------------- 5. the run
# n_batches=2 x diffusion_batch_size=5 = 10 backbones, matching campaign.yaml.
say "5. design 10 backbones"
# rfd3 has skip_existing=True, so a re-run of this script after a later step
# failed will skip every backbone already on disk and finish in seconds. The
# cost per backbone is the one number this pilot exists to measure, so count
# what is already there and refuse to report a timing that was not measured.
N_BEFORE=$(count_files "$WORK/designs" \( -name '*.cif.gz' -o -name '*.cif' -o -name '*.pdb' \))
START=$(date +%s)
rfd3 design \
  inputs="$WORK/designs.json" \
  out_dir="$WORK/designs" \
  n_batches=2 \
  diffusion_batch_size=5 \
  inference_sampler.num_timesteps=200 \
  inference_sampler.step_scale=1.5 \
  prevalidate_inputs=True \
  2>&1 | tee "$WORK/rfd3.log" || die "rfd3 design failed; see $WORK/rfd3.log"
END=$(date +%s)
ELAPSED=$((END - START))

# RFdiffusion3 writes gzipped mmCIF (one model per file), NOT PDB.
N_BACKBONES=$(count_files "$WORK/designs" \( -name '*.cif.gz' -o -name '*.cif' -o -name '*.pdb' \))
[ "$N_BACKBONES" -gt 0 ] || die "rfd3 produced no structures; see $WORK/rfd3.log"
N_NEW=$((N_BACKBONES - N_BEFORE))
if [ "$N_NEW" -gt 0 ]; then
  PER=$(python3 -c "print(round($ELAPSED / $N_NEW, 1))")
  echo "$N_NEW backbones in ${ELAPSED}s = ${PER}s each ($N_BACKBONES on disk)"
else
  PER=0
  echo "$N_BACKBONES backbones already on disk; none generated, so this run measures no timing"
fi

# --------------------------------------------------------- 6. sequences
say "6. ProteinMPNN sequences"
MPNN_CKPT="$CKPT_DIR/proteinmpnn_v_48_020.pt"
[ -f "$MPNN_CKPT" ] || die "ProteinMPNN checkpoint not found at $MPNN_CKPT"
mkdir -p "$WORK/sequences"
SEQ_OK=0
shopt -s nullglob
for pdb in "$WORK"/designs/*.cif.gz "$WORK"/designs/*.cif "$WORK"/designs/*.pdb; do
  # Chain A is the designed binder; everything else is the fixed target.
  # The CLI demands all four of model_type, checkpoint_path, is_legacy_weights
  # and structure_path whenever --config_json is absent; there are no usable
  # defaults. is_legacy_weights is TRUE for proteinmpnn_v_48_020.pt: its pickle
  # holds "model_state_dict", the original LigandMPNN-repo layout, where the
  # non-legacy loader requires a "model" key and raises TypeError without one.
  mpnn --model_type protein_mpnn \
       --checkpoint_path "$MPNN_CKPT" \
       --is_legacy_weights 1 \
       --structure_path "$pdb" \
       --out_directory "$WORK/sequences" \
       --designed_chains A \
       --number_of_batches 2 \
       --write_fasta 1 \
    >>"$WORK/mpnn.log" 2>&1 && SEQ_OK=$((SEQ_OK+1)) || true
done
echo "sequences written for $SEQ_OK of $N_BACKBONES backbones (see $WORK/mpnn.log)"
# Do not sail past a step that produced nothing; the loop swallows per-file
# failures on purpose, so the count is the only check there is.
[ "$SEQ_OK" -gt 0 ] || die "ProteinMPNN produced no sequences. See $WORK/mpnn.log"

# ------------------------------------------------------------ 7. scoring
# Pure geometry, no GPU. Each design is put back into 1JK8's frame by sequence
# alignment and Kabsch before anything is reported; a design whose target does
# not superpose is refused rather than scored.
# A spiked unit: a real T cell receptor, scored as if it were a design. Its
# answer is already published, so if this machine disagrees, nothing else it
# computes should be believed.
say "7. known-answer check"
cd "$SRC"
python3 scripts/known_answer_check.py \
  || die "the known-answer check failed: scoring on this box is wrong, so the design scores would be too."

say "8. score against the registered objective"
PYTHONPATH=src python3 -c "
import sys, json; sys.path.insert(0,'src')
from dq8screen import design
r = design.score_designs('$CAMPAIGN/campaign.yaml', '$WORK/designs')
print('scored  :', r['designs_scored'], ' refused:', r['designs_rejected'])
print('passing :', r['passing'], 'of', r['designs_scored'])
print('thresholds:', r['thresholds'])
print('r(coverage, binder length):', r['confounder']['r_coverage_vs_binder_residues'])
print()
print('%-34s %6s %9s %7s %7s' % ('design','len','coverage','spec','clash'))
for d in r['designs'][:15]:
    print('%-34s %6d %9.1f %7.3f %7d' % (d['design'][:34], d['binder_residues'],
          d['coverage_A2'], d['specificity'], d['clashes_full_structure']))
for e in r['rejections'][:5]:
    print('REFUSED', e['design'], '-', e['error'][:100])
" || die "scoring failed"

# ------------------------------------------------------------- 8. package
say "9. package"
python3 - "$WORK" "$ELAPSED" "$N_BACKBONES" "$N_NEW" "$PER" <<'PY'
import json, os, subprocess, sys
work, elapsed, n, n_new, per = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
                                int(sys.argv[4]), float(sys.argv[5]))
path = f"{work}/timing.json"

# A re-run that regenerated nothing measured nothing. Keep the earlier real
# measurement rather than overwrite it with a few seconds of skipping files.
if n_new <= 0 and os.path.exists(path):
    old = json.load(open(path))
    if old.get("timing_measured"):
        old["note"] = (old.get("note", "") + " Kept from the run that generated "
                       "the backbones; a later run skipped them.").strip()
        json.dump(old, open(path, "w"), indent=2)
        print(open(path).read())
        raise SystemExit(0)

gpu = subprocess.run(["nvidia-smi","--query-gpu=name,memory.total",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
record = {
    "gpu": gpu,
    "backbones": n,
    "backbones_generated_this_run": n_new,
    "timing_measured": n_new > 0,
    "design_seconds_total": elapsed if n_new > 0 else None,
    "design_seconds_per_backbone": per if n_new > 0 else None,
    "projected_100_backbone_hours": round(per * 100 / 3600, 2) if n_new > 0 else None,
    "note": ("Design step only. Install, checkpoint download and scoring excluded."
             if n_new > 0 else
             "No backbone was generated on this run, so no timing was measured."),
}
json.dump(record, open(path, "w"), indent=2)
print(open(path).read())
PY

cd "$WORK"
cp "$SRC/$CAMPAIGN/published/designs.json" . 2>/dev/null || true
cp "$SRC/$CAMPAIGN/published/designs.csv" . 2>/dev/null || true
tar czf pilot-results.tar.gz \
  designs sequences timing.json designs.json designs.csv \
  rfd3.log mpnn.log designs.json target.pdb 2>/dev/null || \
tar czf pilot-results.tar.gz designs timing.json rfd3.log

say "done"
echo "Bring this back: $WORK/pilot-results.tar.gz"
ls -lh "$WORK/pilot-results.tar.gz"
echo
echo "STOP THE POD when the download finishes - it bills until you do."
