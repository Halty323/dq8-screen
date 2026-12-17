#!/usr/bin/env bash
# dq8-binder-exposed: tell the generator which receptor residues to leave alone.
#
# Paste this into a rented GPU box and run it. Campaign 6 of this project.
#
#   bash scripts/runpod_exposed.sh    # from a dq8-screen checkout
#   bash runpod_exposed.sh            # from anywhere; clones one for itself
#
# WHAT THIS CAMPAIGN IS
#
# Five campaigns have produced 250 scored designs against the consensus TCR
# footprint and none has passed. The criterion they die on is specificity:
# 4 of 250 clear it, and only one of those four also clears coverage, while
# 135 of 250 clear coverage and 43 have no clashes. Specificity falls only when
# a binder buries area OFF the footprint, so the question is where that area
# goes - and scripts/spill_analysis.py answered it on CPU before this campaign
# was written:
#
#   - the spill is CONCENTRATED. Five receptor residues carry 64% of all
#     off-footprint area; ten carry 86%.
#   - the worst three are on the insulin peptide itself (C4, C14, C9 in 1JK8's
#     numbering) and carry 49% between them.
#   - every one of the worst eight sits in a GAP in the footprint: a residue the
#     three crystallised TCRs do not all touch, wedged between residues they do.
#     The designs are burying the holes in the footprint.
#   - mean spill is 72.3 A^2 a design and 58.0 A^2 of it is on those eight. The
#     bar needs under about 24 A^2.
#
# THE LEVER. rfd3/inference/input_parsing.py accepts `select_exposed` beside
# `select_hotspots` and maps it to the annotation ("rasa_bin", 2, 3): a trained
# conditioning signal saying a target residue should STAY solvent-exposed.
# Nothing in this project has ever used it.
#
# SO THIS IS AN A/B WITH ONE VARIABLE. 75 backbones with campaign 5's
# conditioning exactly, 75 with the same plus `select_exposed` on those eight,
# nothing else different. Four hypotheses are registered: does the spill on
# those residues fall (H1), does specificity rise (H2), what does coverage cost
# (H3), and - the one that matters most - is the spill MOVED rather than
# removed (H4). H4 is the way H1 can be true and worthless.
#
# WHAT ELSE IS FIXED HERE, from campaign 5's results
#
#   - THE FRAME TOLERANCE FOR PREDICTED COMPLEXES IS 3.0 A, not 1.0. Campaign 5
#     registered 1.0 A, which was written for the arms where rfd3 COPIES the
#     target (0.0395 A measured over 250 designs), and applied it to predicted
#     complexes, where the best this pipeline has ever managed is 1.229 A. All
#     25 therefore had their geometry NOT APPLIED. 3.0 A is not a new number: it
#     is the interpretability gate campaign 5 already registered for the same
#     decision, and its 25 complexes split cleanly on it (18 at or under 2.80 A,
#     then a gap, then 7 above 6.07 A).
#   - INTERFACE PAE IS THE INTERFACE CRITERION AND ipTM IS A COLUMN. Campaign
#     5's complex decoy settled it: all 25 designs AND all 5 shuffles cleared
#     ipTM >= 0.50 over completely overlapping ranges, while interface PAE put
#     2 of 25 designs and 0 of 5 shuffles under 10 A.
#   - BINDER LENGTH IS NOT TOUCHED. Campaign 5 moved it from 60-85 to 50-70 and
#     neither spill nor coverage moved with it.
#
# THE TARGET CONTROL RUNS FIRST, before any design, as in campaign 5: two folds
# of the binder-free target, one with alignments and one without. The second is
# the MSA-DELIVERY CONTROL - a chain whose alignment is not found is folded
# single-sequence with NO error raised, so two identical predictions would mean
# the alignments never reached the model, and that must not be written up as
# "alignments did not help".
#
#   bash fetch_assets.sh /workspace   # on a cheap box: 5.7 GB of checkpoints,
#                                     # the wheels, and the 3.5 MB of alignments
#   bash runpod_exposed.sh            # on the GPU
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
# Override if you want to: WORK=/some/dir, CKPT_DIR=/some/dir,
# DQ8_ASSETS=/path/to/dq8-assets, DQ8_REPO=/path/to/checkout, REPO=<git url>,
# FOLD_BUDGET_MIN=<minutes>, SKIP_COMPLEX=1, SKIP_SEQUENCES=1.
#
# RESUMING a run whose terminal died: point WORK at the directory the
# first run used, or it will start an empty one and redo everything.
#   WORK=/root/dq8-screen/scripts/dq8-binder-exposed ./runpod_exposed.sh
# Add SKIP_SEQUENCES=1 if ProteinMPNN already finished; the script tries
# to work that out from the files, and this is the override for when it
# gets it wrong. rfd3 and rf3 skip their own finished work on their own.
#
# What it needs: an NVIDIA GPU with CUDA 12.x and at least ~16 GB, Python
# 3.12+, ~70 GB of disk, and outbound access to pypi.org, github.com,
# files.ipd.uw.edu, files.rcsb.org and openfold.s3.amazonaws.com.
#
# PROJECTED COST on an A40, from rates campaigns 4 and 5 MEASURED on the
# hardware rather than guessed: 31 min of design (two arms of 75 at 12.4 s a
# backbone), 25 min of sequences (450 at 3.3 s), 67 min of monomer folds (450 at
# 8.9 s) and 26 min of complex folds (39 at 39.5 s). About 2 h 30 m against a
# registered 240-minute budget.
#
# What it produces: exposed-results.tar.gz. Bring the whole thing back.
#
# Loud and early-failing by design. Scoring has been rehearsed at this exact
# scale on synthetic input (scripts/rehearse_scoring.py, ~100 s of CPU for the
# whole campaign, with a predicted target deliberately displaced so BOTH sides
# of the 3.0 A tolerance are exercised), but no part of it has run on a GPU.

set -euo pipefail

REPO="${REPO:-https://github.com/Halty323/dq8-screen.git}"
CAMPAIGN="campaigns/dq8-binder-exposed"
# Each campaign gets its own working directory. Sharing one would let a
# previous campaign's backbones sit in ./designs, where this run would
# count them, score them and fold them as if it had made them.
WORK_SUBDIR="dq8-binder-exposed"
# >>> SHARED PROLOGUE: keep byte-identical with runpod_pilot.sh.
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

# ------------------------------------------------------- 2b. the two arms
# The shared prologue has run design-prepare and copied designs.json. This
# campaign has TWO arms, so it has two more inputs files, and the one thing it
# changes between them is a list of eight residue labels. Both are copied here
# and the difference between them is checked before any GPU time is spent.
#
# prepare() has already verified that list against the file it was measured
# from - the pinned sha256 AND a re-derivation under the registered 5% rule -
# and refused if the exposed set intersected the hotspots.
say "2b. the two design arms"
for ARM_FILE in "$SRC/$CAMPAIGN"/_work/designs.*.json; do
  cp "$ARM_FILE" "$WORK/"
done
cd "$WORK"
python3 -c "
import json
b = json.load(open('designs.baseline.json'))
e = json.load(open('designs.exposed.json'))
(bn, be), = b.items()
(en, ee), = e.items()
assert 'select_exposed' not in be, 'the baseline arm carries select_exposed'
assert ee.get('select_exposed'), 'the exposed arm carries no select_exposed'
rest = {k: v for k, v in ee.items() if k != 'select_exposed'}
assert rest == be, 'the arms differ in more than select_exposed: %r' % (
    {k: (be.get(k), rest.get(k)) for k in set(be) | set(rest)
     if be.get(k) != rest.get(k)},)
print('ARM INPUT CONTROL PASSED: the two arms differ in exactly one key')
print('  baseline:', bn)
print('  exposed :', en, '->', ee['select_exposed'])
" || die "the two arm inputs differ in more than select_exposed"

say "4. checkpoints (~5.7 GB, from files.ipd.uw.edu)"
mkdir -p "$CKPT_DIR"
export FOUNDRY_CHECKPOINT_DIRS="$CKPT_DIR"

# Three this time: the designer, the sequence model, and RoseTTAFold3. The
# registered names are "proteinmpnn" and "rf3" - "mpnn" is only the console
# script and `foundry install --help` says it anyway, wrongly.
CKPT_NAMES="rfd3 proteinmpnn rf3"
VERIFY="$SRC/scripts/verify_checkpoints.py"
HAVE_ALL=0
if [ -f "$VERIFY" ] && python3 "$VERIFY" "$CKPT_DIR" $CKPT_NAMES; then
  echo "checkpoints are already here and match; skipping the download"
  HAVE_ALL=1
fi
if [ "$HAVE_ALL" = 0 ]; then
  heartbeat_start "downloading checkpoints"
  foundry install $CKPT_NAMES --checkpoint-dir "$CKPT_DIR" \
    || { heartbeat_stop; die "checkpoint download failed"; }
  heartbeat_stop
  # `foundry install` skips a file that exists without checking its size or
  # hash, so a truncated download survives it and prints "Installation
  # complete!" over itself. Seen for real: 27 MB where 2.7 GB belonged.
  if [ ! -f "$VERIFY" ]; then
    echo "note: $VERIFY not found, skipping the check"
  elif ! python3 "$VERIFY" "$CKPT_DIR" $CKPT_NAMES; then
    echo "re-downloading what did not verify"
    heartbeat_start "downloading checkpoints"
    foundry install $CKPT_NAMES --force --checkpoint-dir "$CKPT_DIR" \
      || { heartbeat_stop; die "checkpoint re-download failed"; }
    heartbeat_stop
    python3 "$VERIFY" "$CKPT_DIR" $CKPT_NAMES \
      || die "checkpoints still do not match after re-downloading."
  fi
fi
ls -lh "$CKPT_DIR"

RFD3_CKPT="$CKPT_DIR/rfd3_latest.ckpt"
MPNN_CKPT="$CKPT_DIR/proteinmpnn_v_48_020.pt"
RF3_CKPT="$CKPT_DIR/rf3_foundry_01_24_latest_remapped.ckpt"
for f in "$RFD3_CKPT" "$MPNN_CKPT" "$RF3_CKPT"; do
  [ -f "$f" ] || die "$f is missing after the download step"
done

# The registered seed, set once: the target control at 4c and the design step at
# 5 both read it, and two literals could drift apart.
SEED=20261216

# ------------------------------------------------------------ 4b. alignments
# Before anything else, and cheap: 3.5 MB from openfold.s3.amazonaws.com,
# verified against the sha256 pinned in data/msa_sources.json. If
# fetch_msas.py was run on a cheaper box, the files are already in
# $ASSETS/dq8-msas and only the crop runs here.
say "4b. alignments for the three target chains"
cd "$SRC"
MSA_DIR="$CAMPAIGN/_work/msas"
if [ -n "${ASSETS:-}" ] && [ -d "$ASSETS/dq8-msas" ]; then
  echo "using prefetched alignments in $ASSETS/dq8-msas"
  python3 scripts/fetch_msas.py "$CAMPAIGN" --assets "$ASSETS" \
    || die "cropping the prefetched alignments failed"
else
  python3 scripts/fetch_msas.py "$CAMPAIGN" --assets "$WORK" \
    || die "could not fetch the alignments. The complex arm cannot run without
them: folding the target single-sequence is exactly what campaign 4 did, and
its own control refused the arm at 18.5 A."
fi
for chain in A B C; do
  [ -f "$MSA_DIR/$chain.a3m" ] || die "$MSA_DIR/$chain.a3m is missing.
A target chain with no alignment is folded single-sequence with NO error
raised, which is the silent wrong answer this step exists to prevent."
done

# ------------------------------ 4c. the gate: can RF3 fold DQ8 WITH alignments?
# BEFORE ANY DESIGN, not last. This control decides whether the complex arm means
# anything at all, and campaign 4 ran it after spending its fold budget on an arm
# that was already dead. It cannot run before step 4, because it needs the RF3
# checkpoint and the registered seed - putting it above that step is exactly the
# `RF3_CKPT: unbound variable` this script died on at 01:30 UTC on 16 Dec, on a
# billing pod, before a single backbone. Two folds: with the alignments and the
# other with them withheld. The
# second is the MSA-delivery control, and both together are the first
# measurement anyone here has of what a complex fold costs.
say "4c. target control, with and without alignments"
python3 scripts/fold_controls.py target-input "$CAMPAIGN" \
  "$WORK/fold_inputs_target.json" --msa-dir "$MSA_DIR" \
  || die "writing the target control failed"
# Counted before, for the same reason as the fold probe: on a resumed run rf3
# skips both of these and the elapsed time would be the cost of skipping them.
# This is the only measurement anyone here has of a complex fold.
N_TARGET_BEFORE=$(count_files "$WORK/folds_target" -maxdepth 2 -name '*_model.cif*')
TARGET_T0=$(date +%s)
heartbeat_start "folding the target twice"
rf3 fold \
  inputs="$WORK/fold_inputs_target.json" \
  out_dir="$WORK/folds_target" \
  ckpt_path="$RF3_CKPT" \
  seed=$SEED n_recycles=10 num_steps=50 diffusion_batch_size=5 \
  skip_existing=true \
  || { heartbeat_stop; echo "note: the target control did not run"; }
heartbeat_stop
TARGET_ELAPSED=$(( $(date +%s) - TARGET_T0 ))
N_TARGET=$(count_files "$WORK/folds_target" -maxdepth 2 -name '*_model.cif*')
N_TARGET_NEW=$(( N_TARGET - N_TARGET_BEFORE ))
if [ "$N_TARGET_NEW" -gt 0 ]; then
  COMPLEX_MEASURED=1
  PER_COMPLEX=$(python3 -c \
    "print(round($TARGET_ELAPSED / $N_TARGET_NEW, 1))")
else
  COMPLEX_MEASURED=0
  PER_COMPLEX=$(PYTHONPATH=src python3 -c "
import json, pathlib
p = pathlib.Path('$CAMPAIGN/published/timing.json')
v = None
if p.exists():
    v = json.loads(p.read_text()).get('complex_fold_seconds_each')
print(v if v else 0)")
  echo "the target folds were already on disk, so this run does not measure"
  echo "what a complex fold costs"
fi
printf 'two target folds in %dm%02ds: %s s a complex fold (%d predicted)\n' \
  $((TARGET_ELAPSED / 60)) $((TARGET_ELAPSED % 60)) "$PER_COMPLEX" "$N_TARGET"

python3 scripts/fold_controls.py target-check "$CAMPAIGN" "$WORK/folds_target" \
  | tee "$WORK/target_control.txt"

# The gate, read back out of the control's own output rather than re-derived,
# so the script and the control cannot disagree about what it said.
COMPLEX_OK=1
if grep -q "UNINTERPRETABLE" "$WORK/target_control.txt"; then
  COMPLEX_OK=0
  echo
  echo "THE COMPLEX ARM IS REFUSED BY ITS OWN CONTROL, as in campaign 4."
  echo "Its criteria will NOT be applied. The monomer arm still runs and is"
  echo "still worth running, and H1, H2 and the decoy do not depend on this."
fi
if grep -q "NOT DELIVERED" "$WORK/target_control.txt"; then
  COMPLEX_OK=0
  echo
  echo "THE ALIGNMENTS DID NOT REACH THE MODEL. Do not report this run as"
  echo "'alignments did not help': the campaign's central change never"
  echo "happened. The complex arm is uninterpretable for a different reason"
  echo "than campaign 4's and the cause is in this pipeline, not in RF3."
fi

# ------------------------------------------------------- 5. 150 backbones
# TWO ARMS, 15 batches x 5 = 75 backbones each, 150 in all, matching
# campaign.yaml. The arms differ in exactly one key of the rfd3 inputs file:
# the exposed arm carries `select_exposed` on the eight receptor residues that
# carry 80% of the measured off-footprint area, and the baseline arm does not.
#
# TWO SEPARATE INVOCATIONS, not one inputs file with two top-level keys. rfd3's
# dataset is keyed on those names (rfd3/inference/datasets.py: `names =
# list(self.data.keys())`) and nothing in the package states how `n_batches`
# divides across several of them. Two runs of 15 batches of 5 is unambiguously
# 75 each. Guessing wrong would either halve the experiment or double the bill,
# and the bill is paid by the hour on a rented card.
#
# ARM SEEDS ARE REGISTERED AND DIFFERENT: 20261220 and 20261221. Independent
# samples, not a paired design - with different conditioning the diffusion
# trajectories diverge from the first step, so a shared seed would pair nothing.
N_BATCHES=15
BATCH_SIZE=5
PER_ARM=$(( N_BATCHES * BATCH_SIZE ))
WANT_BACKBONES=$(( PER_ARM * 2 ))
ARMS="baseline exposed"
SEED_baseline=20261220
SEED_exposed=20261221
say "5. design $WANT_BACKBONES backbones (50-70 aa), two arms of $PER_ARM"
mkdir -p "$WORK/designs"
N_BEFORE=$(count_files "$WORK/designs" -name '*.cif*')
DESIGN_T0=$(date +%s)
for ARM in $ARMS; do
  ARM_INPUTS="$WORK/designs.$ARM.json"
  [ -s "$ARM_INPUTS" ] || die "$ARM_INPUTS is missing; step 2 writes it"
  eval "ARM_SEED=\$SEED_$ARM"
  echo
  echo "  arm $ARM, seed $ARM_SEED, $PER_ARM backbones"
  python3 -c "
import json,sys
d=json.load(open(sys.argv[1]))
(name,entry), = d.items()
print('   ', name, '| select_exposed:', entry.get('select_exposed', 'none'))
" "$ARM_INPUTS"
  heartbeat_start "designing ($ARM)"
  rfd3 design \
    inputs="$ARM_INPUTS" \
    out_dir="$WORK/designs" \
    ckpt_path="$RFD3_CKPT" \
    n_batches=$N_BATCHES \
    diffusion_batch_size=$BATCH_SIZE \
    seed=$ARM_SEED \
    inference_sampler.num_timesteps=200 \
    inference_sampler.step_scale=1.5 \
    prevalidate_inputs=true \
    || { heartbeat_stop; die "rfd3 design failed on arm $ARM"; }
  heartbeat_stop
done
DESIGN_ELAPSED=$(( $(date +%s) - DESIGN_T0 ))
N_AFTER=$(count_files "$WORK/designs" -name '*.cif*')
N_NEW=$(( N_AFTER - N_BEFORE ))
printf 'designed %d new backbones in %dm%02ds\n' \
  "$N_NEW" $((DESIGN_ELAPSED / 60)) $((DESIGN_ELAPSED % 60))
# rfd3 has skip_existing=True, so a re-run over a full directory returns in
# seconds having done nothing. Reporting a cost per backbone from that run
# would be reporting the speed of skipping files. But a run that finished the
# design step and then lost its terminal is exactly the case worth resuming,
# and on a billing pod re-designing 150 backbones to recover is 31 minutes of
# nothing. So: refuse the TIMING, not the run, and only when the directory
# really does hold everything the campaign registered.
if [ "$N_NEW" -gt 0 ]; then
  DESIGN_MEASURED=1
  PER_BACKBONE_NOTE="$(python3 -c \
    "print(round($DESIGN_ELAPSED / $N_NEW, 1), 's a backbone')")"
elif [ "$N_AFTER" -ge "$WANT_BACKBONES" ]; then
  DESIGN_MEASURED=0
  PER_BACKBONE_NOTE="backbone cost not measured by this run"
  echo
  echo "RESUMING: all $WANT_BACKBONES backbones were already on disk, so rfd3"
  echo "skipped the design step. This run does NOT measure the cost per"
  echo "backbone; timing.json keeps whatever an earlier run measured and"
  echo "records timing_measured=false for this one. Everything after this"
  echo "step runs normally."
else
  die "no new backbones, and only $N_AFTER of $WANT_BACKBONES on disk. rfd3
has skip_existing=True, so it skipped what is there and produced nothing new,
which means it failed rather than finished. Fix that before going on: a short
backbone set would quietly change every count in the campaign."
fi

# BOTH ARMS, SEPARATELY. A total of 150 says nothing about the comparison: 150
# from one arm and none from the other would pass a total check and leave the
# campaign with no control. The scorer attributes each design to an arm from
# its file name and rejects one that matches neither, so a wrong prefix here
# would be caught too - but it would be caught after the GPU had been paid for.
for ARM in $ARMS; do
  # The name is READ OFF the file rfd3 was handed, not built from what this
  # script thinks the arm is called. rfd3 writes
  # `<input file stem>_<key>_<batch>_model_<k>`, and with one input file per
  # arm the stem carries the arm too, so a real baseline design is
  # `designs.baseline_dq8-binder-exposed-baseline_12_model_3.cif.gz`. Matching
  # `designs_<key>_` found 0 of 75 on a billing pod at 01:19 on 17 Dec with
  # all 150 backbones sitting on disk. The key is matched as a whole
  # underscore-delimited segment, which is what the name guarantees.
  ARM_NAME=$(python3 -c "
import json, sys
(name, _), = json.load(open(sys.argv[1])).items()
print(name)" "$WORK/designs.$ARM.json") \
    || die "cannot read the design name out of $WORK/designs.$ARM.json"
  N_ARM=$(count_files "$WORK/designs" -maxdepth 1 -name "*_${ARM_NAME}_*.cif*")
  printf '  arm %-9s %3d backbones on disk (%s)\n' "$ARM" "$N_ARM" "$ARM_NAME"
  [ "$N_ARM" -ge "$PER_ARM" ] || die "arm $ARM has $N_ARM of $PER_ARM backbones.
A two-arm comparison with an unequal or short arm is not the campaign that was
registered. Do not go on."
done

# ---------------------------------------------------------- 6. sequences
# --write_structures 1 matters: the fold step reads its sequences off these
# CIFs, where they carry chain labels and coordinates to check against. The
# FASTA has neither, so on a four-chain input nothing in it says where the
# binder ends.
say "6. ProteinMPNN sequences (3 per backbone)"
mkdir -p "$WORK/sequences"
SEQ_T0=$(date +%s)
SEQ_OK=0
SEQ_SKIPPED=0

# SKIP_SEQUENCES=1 takes the sequences on disk as final and does not run mpnn
# at all. The per-backbone skip below infers the same thing from the file
# names, but an inference can be wrong about someone else's directory, and
# being wrong costs 25 minutes of billing GPU for answers the registered seed
# makes identical. This is the override for when you know they are done.
# It still refuses to continue with an empty directory.
if [ "${SKIP_SEQUENCES:-0}" = "1" ]; then
  SEQ_ON_DISK=$(count_files "$WORK/sequences" -maxdepth 1 \( -name '*.cif' -o -name '*.cif.gz' \))
  SEQ_FASTAS=$(count_files "$WORK/sequences" -maxdepth 1 -name '*.fa' -size +0c)
  echo "SKIP_SEQUENCES=1: taking what is in $WORK/sequences as final"
  echo "  $SEQ_ON_DISK designed structures, $SEQ_FASTAS FASTA files"
  [ "$SEQ_ON_DISK" -gt 0 ] || die "SKIP_SEQUENCES=1 but $WORK/sequences holds no
structures. Either WORK points somewhere else than the run you are resuming, or
the sequences were never written. Check with: ls \"$WORK/sequences\" | head"
  SEQ_SKIPPED=$SEQ_ON_DISK
fi

for cif in "$WORK"/designs/*.cif "$WORK"/designs/*.cif.gz; do
  # Not `[ test ] && break`: under set -e an AND-list whose left side fails
  # returns non-zero, and that is the kind of thing that kills a billing run.
  if [ "${SKIP_SEQUENCES:-0}" = "1" ]; then
    break
  fi
  [ -e "$cif" ] || continue
  # mpnn has no skip_existing of its own. A re-run after a dropped connection
  # would re-derive every sequence - the same answers, since the seed is
  # registered, for 25 minutes of billing GPU.
  #
  # The naming is taken from campaign 4's own published output, not from
  # memory: X.cif.gz in gives X.cif.fa and X.cif_b{0,1,2}_d0.cif.gz out. The
  # marker is the FASTA plus the full set of structures, because a backbone
  # interrupted part way through writing must be redone, not counted. Matched
  # exactly rather than by prefix: a glob on the stem would let a finished
  # backbone 10 mark an unfinished backbone 1 as done.
  SEQ_BASE="$(basename "$cif")"
  SEQ_BASE="${SEQ_BASE%.gz}"
  SEQ_WRITTEN=$(count_files "$WORK/sequences" -maxdepth 1 -name "${SEQ_BASE}_b*_d0.cif.gz" -size +0c)
  if [ -s "$WORK/sequences/$SEQ_BASE.fa" ] \
     && [ "$SEQ_WRITTEN" -ge 3 ]; then
    SEQ_SKIPPED=$(( SEQ_SKIPPED + 1 ))
    continue
  fi
  if mpnn --model_type protein_mpnn \
          --checkpoint_path "$MPNN_CKPT" \
          --is_legacy_weights 1 \
          --structure_path "$cif" \
          --out_directory "$WORK/sequences" \
          --designed_chains A \
          --number_of_batches 3 \
          --seed $SEED \
          --write_fasta 1 \
          --write_structures 1; then
    SEQ_OK=$(( SEQ_OK + 1 ))
  else
    echo "note: mpnn failed on $(basename "$cif")"
  fi
done
SEQ_ELAPSED=$(( $(date +%s) - SEQ_T0 ))
if [ "$SEQ_SKIPPED" -gt 0 ]; then
  SEQ_MEASURED=0
  printf 'reused the sequences of %d backbones from an earlier run; this run\n' \
    "$SEQ_SKIPPED"
  printf 'does not measure what a sequence costs\n'
else
  SEQ_MEASURED=1
fi
# NOT '*.cif*': mpnn writes one FASTA per backbone as <name>.cif.fa, which that
# glob matched, so campaign 4 counted 500 "designed structures" for 400.
N_SEQ=$(count_files "$WORK/sequences" \( -name '*.cif' -o -name '*.cif.gz' \))
printf 'sequences for %d backbones in %dm%02ds: %d designed structures\n' \
  "$SEQ_OK" $((SEQ_ELAPSED / 60)) $((SEQ_ELAPSED % 60)) "$N_SEQ"
[ $(( SEQ_OK + SEQ_SKIPPED )) -gt 0 ] || die "ProteinMPNN produced nothing, and
nothing was on disk to reuse. Without this the run would tar up a result with
no sequences in it and look like it worked."
[ "$N_SEQ" -gt 0 ] || die "ProteinMPNN wrote no structures. Pass
--write_structures 1; the FASTA alone cannot say where the binder ends."


# ------------------------------------------------------- 7. the controls
# Before any scoring. The known-answer check is the only thing that has ever
# caught the two chain-mapping bugs in this pipeline, both of which gave
# confident wrong numbers and raised nothing. It scores with publish=False:
# in campaign 4's rehearsal it was found to be overwriting the results it
# was checking.
say "7. known-answer check"
cd "$SRC"
python3 scripts/known_answer_check.py \
  || die "the known-answer control failed: a real receptor no longer scores
878.7 A^2 through this scorer. Nothing downstream can be trusted."

say "8. score the geometry, and test H1 and H2"
PYTHONPATH=src python3 -c "
import sys; sys.path.insert(0,'src')
from dq8screen import design
r = design.score_designs('$CAMPAIGN/campaign.yaml', '$WORK/designs')
print('scored  :', r['designs_scored'], ' refused:', r['designs_rejected'])
print('passing :', r['passing'], 'of', r['designs_scored'], '(geometry only)')
print('r(coverage, binder length):', r['confounder']['r_coverage_vs_binder_residues'],
      ' limit', r['confounder']['limit'])
print('r(specificity, total buried):',
      r['confounder']['r_specificity_vs_total_buried_A2'])
h = r.get('H1_shorter_binders_spill_less')
if h:
    print()
    print('H1 - do 50-70 aa binders spill less than campaign 4 60-83 aa ones?')
    print('  off-footprint median: %.1f A^2 here vs %.1f A^2 there'
          % (h['this_campaign_median_A2'], h['comparison_median_A2']))
    print('  Mann-Whitney U=%s, p=%s, rank-biserial=%s, n=%d vs %d'
          % (h['U'], h['p'], h['rank_biserial'], h['n_a'], h['n_b']))
    print('  supported at alpha 0.05:', h['supported'])
    print('  comparison:', h['comparison_provenance']['form'])
h2 = r.get('H2_shorter_binders_cover_less')
if h2:
    print()
    print('H2 - and do they also COVER less? The other half of the same change.')
    print('  clearing the %s A^2 floor: %d of %d here, %d of %d there'
          % (h2['coverage_floor_A2'], h2['clearing_here'], h2['n_here'],
             h2['clearing_there'], h2['n_there']))
    print('  Fisher exact one-sided p=%s' % h2['p'])
    print('  supported at alpha 0.05:', h2['supported'])
    if h and h['supported'] and h2['supported']:
        print()
        print('  BOTH SUPPORTED: length trades spill against coverage, and the')
        print('  useful range is bracketed between 50 and 83 rather than being')
        print('  as short as possible. That reading was registered in advance.')
print()
print('%-30s %5s %9s %7s %9s %6s' % ('design','len','coverage','spec','off-fp','clash'))
for d in r['designs'][:15]:
    print('%-30s %5d %9.1f %7.3f %9.1f %6d' % (d['design'][:30], d['binder_residues'],
          d['coverage_A2'], d['specificity'], d['off_footprint_A2'],
          d['clashes_full_structure']))
for e in r['rejections'][:5]:
    print('REFUSED', e['design'], '-', e['error'][:100])
" || die "scoring failed"

# ------------------------------------------------- 9. what a fold costs
# The whole reason this step exists on its own. No part of this project has
# ever run RoseTTAFold3, so the cost of a fold is unknown to within an order
# of magnitude. Fold five, measure, project, and refuse to spend more than the
# registered budget without being told to.
#
# CAMPAIGN 4 MEASURED THE MONOMER FOLD: 8.9 s on an A40. The projection below
# is therefore a check rather than a discovery for this arm - but the budget
# here also has to cover the COMPLEX folds, whose cost step 2 measured for the
# first time on the two target controls, and which are four times the tokens.
say "9. measure what one fold costs"
FOLD_BUDGET_MIN="${FOLD_BUDGET_MIN:-$(PYTHONPATH=src python3 -c "
import yaml; print(yaml.safe_load(open('$CAMPAIGN/campaign.yaml'))['fold']['compute_budget_minutes'])")}"
echo "registered budget: ${FOLD_BUDGET_MIN} minutes of folding"

PYTHONPATH=src python3 -c "
import sys; sys.path.insert(0,'src')
from dq8screen import fold
r = fold.fold_inputs('$CAMPAIGN/campaign.yaml', '$WORK/sequences',
                     '$WORK/fold_inputs_monomer.json', mode='monomer')
print('sequences to fold:', r['written'], ' refused:', len(r['refused']))
print('order seed       :', r['order_seed'], '- a budget that runs out leaves a')
print('                   random subset, not one selected on the answer')
for e in r['refused'][:5]:
    print('REFUSED', e['design'], '-', e['error'][:120])
" || die "writing the fold inputs failed"

N_TOFOLD=$(PYTHONPATH=src python3 -c "
import json; print(len(json.load(open('$WORK/fold_inputs_monomer.json'))))")
echo "$N_TOFOLD sequences queued"

# A probe of five, from the head of the seeded order, so the five measured are
# also five of the five hundred eventually folded - no work is thrown away.
PYTHONPATH=src python3 -c "
import json
doc = json.load(open('$WORK/fold_inputs_monomer.json'))
json.dump(doc[:5], open('$WORK/fold_probe.json','w'), indent=2)"
mkdir -p "$WORK/folds"
# Counted BEFORE the probe. Without this the count is every prediction in the
# directory, so a resumed run "probes" the four hundred already there in ten
# seconds and measures a fold at zero.
N_FOLDED_BEFORE=$(count_files "$WORK/folds" -maxdepth 2 -name '*_model.cif*')
PROBE_T0=$(date +%s)
heartbeat_start "folding 5 to measure"
rf3 fold \
  inputs="$WORK/fold_probe.json" \
  out_dir="$WORK/folds" \
  ckpt_path="$RF3_CKPT" \
  seed=$SEED \
  n_recycles=10 \
  num_steps=50 \
  diffusion_batch_size=5 \
  skip_existing=true \
  || { heartbeat_stop; die "rf3 fold failed on the probe. Nothing has been spent
beyond these five; read the traceback before paying for four hundred."; }
heartbeat_stop
PROBE_ELAPSED=$(( $(date +%s) - PROBE_T0 ))
# -maxdepth 2 counts the top-ranked model of each EXAMPLE. Without it the
# per-sample seed-N_sample-M/ directories are counted too - at
# diffusion_batch_size=5 that is six files an example, so the measured cost per
# fold came out six times too cheap and the budget guard projected a run six
# times shorter than it was. The guard is only as safe as this count.
N_PROBE_AFTER=$(count_files "$WORK/folds" -maxdepth 2 -name '*_model.cif*')
N_PROBED=$(( N_PROBE_AFTER - N_FOLDED_BEFORE ))
printf 'folded %d new of 5 in %ds (%d predictions on disk)\n' \
  "$N_PROBED" "$PROBE_ELAPSED" "$N_PROBE_AFTER"

if [ "$N_PROBED" -gt 0 ]; then
  FOLD_MEASURED=1
  PER_FOLD=$(( PROBE_ELAPSED / N_PROBED ))
elif [ "$N_PROBE_AFTER" -ge 5 ]; then
  # Resumed: the probe's five were already on disk, so rf3 skipped them. The
  # cost of a fold is NOT measured by this run. Reuse what an earlier run
  # measured rather than reporting the speed of skipping files.
  FOLD_MEASURED=0
  PER_FOLD=$(PYTHONPATH=src python3 -c "
import json, pathlib
p = pathlib.Path('$CAMPAIGN/published/timing.json')
v = None
if p.exists():
    v = json.loads(p.read_text()).get('fold_seconds_per_prediction')
print(int(v) if v else 0)")
  echo
  echo "RESUMING: the probe's five were already folded, so this run does NOT"
  echo "measure what a fold costs."
  if [ "$PER_FOLD" -gt 0 ]; then
    echo "Using the ${PER_FOLD} s an earlier run measured, for the budget only."
  else
    echo "No earlier measurement to reuse, so the budget cannot be projected."
    echo "Everything queued is folded with skip_existing=true, which means only"
    echo "what is missing is paid for - bounded by what is already on disk."
  fi
else
  die "the probe produced no model files. Either every one early-stopped below
the pLDDT threshold, or rf3 wrote somewhere else."
fi
PROJECTED_MIN=$(( PER_FOLD * N_TOFOLD / 60 ))
printf '\n%s: %d s a fold. %d sequences projects to %d minutes.\n' \
  "$([ "$FOLD_MEASURED" -eq 1 ] && echo MEASURED || echo REUSED)" \
  "$PER_FOLD" "$N_TOFOLD" "$PROJECTED_MIN"
echo "(this is the number the campaign exists to find out, whatever else happens)"

# -------------------------------------------------- 10. fold the rest
say "10. fold the rest, inside the budget"
if [ "$PROJECTED_MIN" -le "$FOLD_BUDGET_MIN" ]; then
  FOLD_INPUT="$WORK/fold_inputs_monomer.json"
  echo "the whole set fits in the budget; folding all $N_TOFOLD"
else
  AFFORDABLE=$(( FOLD_BUDGET_MIN * 60 / (PER_FOLD > 0 ? PER_FOLD : 1) ))
  [ "$AFFORDABLE" -ge 5 ] || AFFORDABLE=5
  echo "PROJECTION EXCEEDS THE BUDGET: ${PROJECTED_MIN} > ${FOLD_BUDGET_MIN} minutes."
  echo "Folding the first $AFFORDABLE of $N_TOFOLD in the seeded order and"
  echo "reporting the subset, which is what the campaign registered. Re-run with"
  echo "FOLD_BUDGET_MIN=<minutes> to spend more; rf3 skips what is already done."
  PYTHONPATH=src python3 -c "
import json
doc = json.load(open('$WORK/fold_inputs_monomer.json'))
json.dump(doc[:$AFFORDABLE], open('$WORK/fold_budgeted.json','w'), indent=2)"
  FOLD_INPUT="$WORK/fold_budgeted.json"
fi

FOLD_T0=$(date +%s)
heartbeat_start "folding"
rf3 fold \
  inputs="$FOLD_INPUT" \
  out_dir="$WORK/folds" \
  ckpt_path="$RF3_CKPT" \
  seed=$SEED \
  n_recycles=10 \
  num_steps=50 \
  diffusion_batch_size=5 \
  skip_existing=true \
  || { heartbeat_stop; die "rf3 fold failed partway. The probe's results are
still in $WORK/folds; re-running skips what is finished."; }
heartbeat_stop
FOLD_ELAPSED=$(( $(date +%s) - FOLD_T0 ))
N_FOLDED=$(count_files "$WORK/folds" -maxdepth 2 -name '*_model.cif*')
printf 'folded %d sequences, %dm%02ds in this step\n' \
  "$N_FOLDED" $((FOLD_ELAPSED / 60)) $((FOLD_ELAPSED % 60))

say "11. score the folds"
PYTHONPATH=src python3 -c "
import sys; sys.path.insert(0,'src')
from dq8screen import fold
r = fold.score_folds('$CAMPAIGN/campaign.yaml', '$WORK/sequences', '$WORK/folds',
                     mode='monomer')
print('scored   :', r['predictions_scored'], ' no model:', r['predictions_missing'],
      '(early stopped:', r['early_stopped'], ')')
print('folding  :', r['folding'], 'of', r['predictions_scored'], 'sequences, on',
      r['backbones_with_a_folding_sequence'], 'of', r['backbones_seen'], 'backbones')
print('threshold:', r['thresholds'])
c = r['confounder']
print('r(scRMSD, length) :', c['r_rmsd_vs_binder_residues'], ' pass:',
      c['r_rmsd_vs_binder_residues_pass'])
print('r(pLDDT,  length) :', c['r_plddt_vs_binder_residues'], ' pass:',
      c['r_plddt_vs_binder_residues_pass'])
print()
print('%-28s %5s %8s %7s  %s' % ('design','len','scRMSD','pLDDT','folds'))
for d in r['predictions'][:20]:
    p = '-' if d['overall_plddt'] is None else '%.3f' % d['overall_plddt']
    print('%-28s %5d %8.3f %7s  %s' % (d['design'][:28], d['binder_residues'],
          d['self_consistency_rmsd_A'], p, 'yes' if d['folds'] else 'no'))
" || die "fold scoring failed"

# ----------------------------------------------- 12. the decoy control
# Ten composition-preserving shuffles through the same path. A
# self-consistency filter that passes a scramble is measuring how foldable an
# amino-acid composition is, which is the same mistake the peptide track's
# models made with hydrophobicity - and that one was caught by exactly this
# control and by nothing else.
say "12. scramble decoy control"
PYTHONPATH=src python3 -c "
import sys; sys.path.insert(0,'src')
from dq8screen import fold
r = fold.write_scramble_inputs('$CAMPAIGN/campaign.yaml', '$WORK/sequences',
                               '$WORK/fold_inputs_scramble.json', count=10)
print('scrambles:', r['written'], '-> ', r['path'])
" || die "writing the scramble control failed"
heartbeat_start "folding scrambles"
rf3 fold \
  inputs="$WORK/fold_inputs_scramble.json" \
  out_dir="$WORK/folds_scramble" \
  ckpt_path="$RF3_CKPT" \
  seed=$SEED n_recycles=10 num_steps=50 diffusion_batch_size=5 \
  skip_existing=true \
  || { heartbeat_stop; echo "note: the scramble control did not run"; }
heartbeat_stop
# And score them. Folding the decoys without scoring them produces no control
# at all: the registered limit is a count of how many clear the filter, and
# until this ran the tarball carried ten predictions and no verdict.
PYTHONPATH=src python3 -c "
import sys, json; sys.path.insert(0,'src')
from dq8screen import fold
r = fold.score_folds('$CAMPAIGN/campaign.yaml', '$WORK/sequences',
                     '$WORK/folds_scramble', mode='scramble')
d = r['decoy']
print('decoys scored:', d['scrambles_scored'],
      ' clearing the filter:', d['scrambles_clearing_the_filter'])
print()
for row in r['predictions']:
    print('  %-30s scRMSD %6.3f  pLDDT %s  clears: %s' % (
        row['design'][:30], row['self_consistency_rmsd_A'],
        '-' if row['overall_plddt'] is None else '%.3f' % row['overall_plddt'],
        'YES' if row['folds'] else 'no'))
print()
if d['filter_discriminates']:
    print('CONTROL PASSES: the self-consistency filter is not passing shuffles.')
else:
    print('CONTROL FAILS. More than one decoy cleared the filter, so the')
    print('monomer arm is measuring how foldable an amino-acid composition is,')
    print('not whether a design folds. Do not report the monomer arm as a')
    print('screen. The peptide track failed in exactly this way.')
" || echo "note: scoring the scramble control failed"


# ------------------------------- 12b. the decoy NOTHING HERE HAS EVER RUN
# Five shuffled binders folded WITH the target, same path, same alignments. If
# a shuffle scores as confidently as a design then ipTM means "two chains were
# given to the model" and the complex arm is the fourth bulk-property screen in
# this project rather than the fix for the third.
#
# It runs even when the target control refused the arm, because it is cheap and
# because knowing the filter does not discriminate is worth having either way.
say "12b. complex decoy control: do ipTM and iPAE tell a design from a shuffle?"
PYTHONPATH=src python3 -c "
import sys; sys.path.insert(0,'src')
from dq8screen import fold
r = fold.write_scramble_inputs('$CAMPAIGN/campaign.yaml', '$WORK/sequences',
                               '$WORK/fold_inputs_scramble_complex.json',
                               count=5, mode='complex', msa_dir='$MSA_DIR')
print(r['written'], 'scrambled complexes;',
      len(r['alignments']), 'target chains carry an alignment')
" || die "writing the complex decoy inputs failed"
heartbeat_start "folding the complex decoys"
rf3 fold \
  inputs="$WORK/fold_inputs_scramble_complex.json" \
  out_dir="$WORK/folds_scramble_complex" \
  ckpt_path="$RF3_CKPT" \
  seed=$SEED n_recycles=10 num_steps=50 diffusion_batch_size=5 \
  skip_existing=true \
  || { heartbeat_stop; echo "note: the complex decoy did not finish"; }
heartbeat_stop
PYTHONPATH=src python3 -c "
import sys; sys.path.insert(0,'src')
from dq8screen import fold
r = fold.score_folds('$CAMPAIGN/campaign.yaml', '$WORK/sequences',
                     '$WORK/folds_scramble_complex', mode='scramble_complex')
d = r['decoy']
for p in r['predictions']:
    print(' ', p['design'], 'ipTM', p['iptm'], 'iPAE', p['interface_pae_A'],
          'confident', p['confident_interface'])
print()
print('%d of %d scrambled complexes cleared ipTM and interface PAE'
      % (d['scrambles_clearing_the_filter'], d['scrambles_scored']))
print('the complex confidence filter discriminates:', d['filter_discriminates'])
if not d['filter_discriminates']:
    print()
    print('THE COMPLEX ARM FAILS AS A SCREEN. Read this before anything else')
    print('in the complex arm: a confident shuffle means the confidence is')
    print('not about binding. Report it, do not patch it.')
print(d['registered_limit'])
" || echo "note: scoring the complex decoy failed"

# ------------------------------------------------------ 14. the complex arm
# The registered slate, not a pass gate: every survivor, then the 8 highest
# specificity, then 10 drawn by the seed. See complex_slate in src/dq8screen/
# fold.py for why, and campaign.yaml for the rule it implements.
say "14. complex arm, on the registered slate"
if [ "${SKIP_COMPLEX:-0}" = 1 ]; then
  echo "SKIP_COMPLEX=1; not run"
elif [ "$COMPLEX_OK" = 0 ]; then
  echo "The target control refused this arm. Its criteria are NOT APPLIED, so"
  echo "folding complexes would produce confident numbers about a target in the"
  echo "wrong shape. Not run, and that is the registered behaviour."
else
  # Budget: whatever is left of the registered minutes, divided by the cost of
  # a complex fold as the two target controls measured it. A crash here used to
  # print as the pre-registered expected zero, which reads identically; the two
  # are told apart.
  if PYTHONPATH=src python3 -c "
import sys, json; sys.path.insert(0,'src')
from pathlib import Path
from dq8screen import fold
slate = fold.complex_slate('$CAMPAIGN/campaign.yaml', mode='monomer')
spent = ($FOLD_ELAPSED + $PROBE_ELAPSED + $TARGET_ELAPSED) / 60.0
left  = max(0.0, $FOLD_BUDGET_MIN - spent)
room  = int(left * 60 / max($PER_COMPLEX, 0.1))
cut   = fold.cut_slate(slate, budget=min(room, len(slate['order'])))
Path('$WORK/complex_slate.json').write_text(json.dumps(
    {'slate': {k: v for k, v in slate.items() if k != 'note'}, 'cut': cut,
     'minutes_left': round(left, 1), 'room_for': room}, indent=2, default=str))
print('%d eligible; %d survivor(s), %d best, %d random'
      % (slate['eligible'], len(slate['survivors']), len(slate['best']),
         len(slate['random'])), file=sys.stderr)
print('%.1f min left, room for %d complex folds at %s s each'
      % (left, room, '$PER_COMPLEX'), file=sys.stderr)
print(cut['verdict'], file=sys.stderr)
print(len(cut['order']))
" > "$WORK/slate.count" 2> "$WORK/slate.err"; then
    N_SLATE=$(cat "$WORK/slate.count")
    sed 's/^/    /' "$WORK/slate.err"
  else
    N_SLATE=error
    echo "THE SLATE FAILED TO BUILD. This is not the expected zero:"
    sed 's/^/    /' "$WORK/slate.err" | tail -20
  fi
  if [ "$N_SLATE" = error ]; then
    echo "The complex arm is not run, and its absence must be reported as a"
    echo "step that did not run - not as nothing having been eligible."
  elif [ "${N_SLATE:-0}" -eq 0 ]; then
    echo "The registered floor of five best and five random does not fit what"
    echo "is left of the budget. The complex arm is reported as NOT RUN rather"
    echo "than run partially: a three-design slate answers nothing and would be"
    echo "quoted as though it had."
  else
    echo "$N_SLATE complex(es) queued"
    PYTHONPATH=src python3 -c "
import sys, json; sys.path.insert(0,'src')
from pathlib import Path
from dq8screen import fold
cut = json.loads(Path('$WORK/complex_slate.json').read_text())['cut']
r = fold.fold_inputs('$CAMPAIGN/campaign.yaml', '$WORK/sequences',
                     '$WORK/fold_inputs_complex.json', mode='complex',
                     names=cut['order'], msa_dir='$MSA_DIR')
print(r['written'], 'written;', len(r['alignments']), 'target chains aligned')
if r['missing_from_slate']:
    print('NOT FOUND IN THE SEQUENCES:', r['missing_from_slate'])
" || die "writing the complex inputs failed"
    heartbeat_start "folding complexes"
    rf3 fold \
      inputs="$WORK/fold_inputs_complex.json" \
      out_dir="$WORK/folds_complex" \
      ckpt_path="$RF3_CKPT" \
      seed=$SEED n_recycles=10 num_steps=50 diffusion_batch_size=5 \
      skip_existing=true \
      || { heartbeat_stop; echo "note: the complex arm did not finish"; }
    heartbeat_stop
    PYTHONPATH=src python3 -c "
import sys; sys.path.insert(0,'src')
from dq8screen import fold
r = fold.score_folds('$CAMPAIGN/campaign.yaml', '$WORK/sequences',
                     '$WORK/folds_complex', mode='complex')
print('complexes scored:', r['predictions_scored'])
print('%-34s %7s %6s %9s %7s %6s' % ('design','frame','ipTM','pred cov','spec','pass'))
for d in r['predictions']:
    print('%-34s %7.3f %6s %9.1f %7.4f %6s' % (
        d['design'][:34], d['predicted_frame_rmsd_A'], d['iptm'],
        d['predicted_coverage_A2'], d['predicted_specificity'], d['folds']))
print()
a = fold.complex_arm_report('$CAMPAIGN/campaign.yaml')
for key in ('survivors','best','random'):
    s = a[key]
    if not s['designs_in_the_slate']:
        continue
    print('%-34s %2d scored, %d confident, %d clearing predicted geometry, %d passing'
          % (s['slate'], s['scored'], s['clearing_iptm_and_interface_pae'],
             s['predicted_complex_clearing_geometry'],
             s['passing_every_criterion']))
h = a.get('H4_most_complexes_are_not_confident')
if h:
    print()
    print('H4 - fewer than half of the RANDOM slate is confident?')
    print('  %s of %s clearing both ipTM and interface PAE' %
          (h['clearing_both'], h['scored']))
    print('  supported:', h['supported'])
    if h['supported'] is False:
        print('  READ THE COMPLEX DECOY FIRST. More than half clearing it is')
        print('  either unusually good designs or a filter that does not')
        print('  discriminate, and only the decoy tells those apart.')
print()
print(a['selection_note'])
" || echo "note: complex scoring failed"
  fi
fi
# ------------------------------------------------------------ 15. package
say "15. package"
cd "$SRC"
PYTHONPATH=src python3 -c "
import json, pathlib
out = pathlib.Path('$CAMPAIGN/published/timing.json')
prior = {}
if out.exists():
    prior = json.loads(out.read_text())
record = {
  'gpu': '''$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)''',
  'seed': $SEED,
  'backbones_generated_this_run': $N_NEW,
  'design_seconds': $DESIGN_ELAPSED,
  'design_seconds_per_backbone': (
      round($DESIGN_ELAPSED / $N_NEW, 2) if $N_NEW else None),
  'sequence_seconds': $SEQ_ELAPSED,
  'designed_structures': $N_SEQ,
  'fold_probe_seconds': $PROBE_ELAPSED,
  'fold_probe_count': $N_PROBED,
  'fold_seconds_per_prediction': $PER_FOLD,
  'sequences_queued_to_fold': $N_TOFOLD,
  'projected_minutes_for_all': $PROJECTED_MIN,
  'fold_budget_minutes': $FOLD_BUDGET_MIN,
  'target_control_seconds': $TARGET_ELAPSED,
  'target_control_predictions': $N_TARGET,
  'complex_fold_seconds_each': $PER_COMPLEX,
  'complex_arm_interpretable': $COMPLEX_OK == 1,
  'fold_seconds_this_step': $FOLD_ELAPSED,
  'predictions_on_disk': $N_FOLDED,
}
# A run resumed after a dropped connection re-measures only the steps that
# actually did work; the rest were skipped, and their 'cost' here would be the
# speed of skipping files. So carry each unmeasured step's numbers over from
# the last run that did measure them, and keep this run's for the rest.
# Discarding the whole record, which is what this used to do, would have lost
# campaign 5's complex-fold cost - the first one this project has measured.
measured = {
    'design': $DESIGN_MEASURED == 1,
    'sequences': $SEQ_MEASURED == 1,
    'folds': $FOLD_MEASURED == 1,
    'complex': $COMPLEX_MEASURED == 1,
}
carry = {
    'design': ('backbones_generated_this_run', 'design_seconds',
               'design_seconds_per_backbone'),
    'sequences': ('sequence_seconds',),
    'folds': ('fold_probe_seconds', 'fold_probe_count',
              'fold_seconds_per_prediction'),
    'complex': ('target_control_seconds', 'complex_fold_seconds_each'),
}
record['steps_measured_this_run'] = measured
record['timing_measured'] = all(measured.values())
for step, keys in carry.items():
    if measured[step]:
        continue
    for key in keys:
        if prior.get(key) is not None:
            record[key] = prior[key]
            record.setdefault('carried_from_an_earlier_run', []).append(key)
if record.get('carried_from_an_earlier_run'):
    print('carried over from an earlier run:',
          ', '.join(record['carried_from_an_earlier_run']))
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
" || echo "note: could not write timing.json"

cp -r "$WORK/designs" "$WORK/sequences" "$CAMPAIGN/published/" 2>/dev/null || true
for d in folds folds_scramble folds_scramble_complex folds_complex \
         folds_target; do
  [ -d "$WORK/$d" ] || continue
  mkdir -p "$CAMPAIGN/published/$d"
  # Confidences and the top-ranked model only: the per-sample subdirectories
  # are several times the size and nothing here reads them.
  ( cd "$WORK/$d" && find . -maxdepth 2 \
       \( -name '*_summary_confidences.json' -o -name '*_ranking_scores.csv' \
          -o -name '*_model.cif*' \) \
       -exec cp --parents -t "$SRC/$CAMPAIGN/published/$d" {} + ) 2>/dev/null || true
done
cp "$WORK/target_control.txt" "$CAMPAIGN/published/" 2>/dev/null || true
cp "$WORK/complex_slate.json" "$CAMPAIGN/published/" 2>/dev/null || true
cp "$MSA_DIR/msa_report.json" "$CAMPAIGN/published/" 2>/dev/null || true
cp "$WORK"/fold_inputs_*.json "$CAMPAIGN/published/" 2>/dev/null || true

TAR="$WORK/exposed-results.tar.gz"
tar czf "$TAR" -C "$SRC" "$CAMPAIGN/published" || die "could not write the tarball"
ls -lh "$TAR"

say "done"
echo "Bring back: $TAR"
echo
echo "The numbers that matter even if nothing passed:"
printf '  %s s a monomer fold, %s s a COMPLEX fold, %s.\n' \
  "$PER_FOLD" "$PER_COMPLEX" "$PER_BACKBONE_NOTE"
echo "  A complex fold had never been measured before this run."
echo
echo "Read $CAMPAIGN/published/target_control.txt before quoting anything"
echo "from the complex arm: it carries the gate AND the MSA-delivery"
echo "control, and either of them can make the arm uninterpretable."
