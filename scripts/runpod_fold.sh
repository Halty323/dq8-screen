#!/usr/bin/env bash
# dq8-binder-fold: a hundred shorter backbones, and the forward fold.
#
# Paste this into a rented GPU box and run it. It installs everything, designs
# 100 backbones at the DQ8 TCR footprint, writes sequences for them, scores
# the geometry, and then does the thing the pilot did not: folds each sequence
# with RoseTTAFold3 and asks whether it comes back as the backbone it was
# written for.
#
#   bash scripts/runpod_fold.sh       # from a dq8-screen checkout
#   bash runpod_fold.sh               # from anywhere; clones one for itself
#
# RUN scripts/fetch_assets.sh FIRST, somewhere cheap. This campaign needs
# three checkpoints totalling 5.7 GB plus 3-4 GB of wheels, and on a GPU pod
# all of that arrives while the GPU bills.
#
#   (on a CPU pod)  bash fetch_assets.sh /workspace
#   (on the GPU)    bash runpod_fold.sh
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
# WHAT IT COSTS, AND THE ONE NUMBER NOBODY KNOWS
#
# Design is measured: 14.7 s a backbone on an A5000, so 100 is about 25
# minutes. ProteinMPNN is seconds. The forward fold has NEVER BEEN RUN by this
# project and its cost is genuinely unknown - RF3 is an AlphaFold3-scale model
# and 400 folds could be twenty minutes or eight hours. So step 9 folds five,
# measures, projects the cost of the rest, and STOPS if the projection exceeds
# the budget registered in campaign.yaml rather than quietly spending it.
# Raise it deliberately with FOLD_BUDGET_MIN=<minutes> if you want to.
#
# Override if you want to: WORK=/some/dir, CKPT_DIR=/some/dir,
# DQ8_ASSETS=/path/to/dq8-assets, DQ8_REPO=/path/to/checkout, REPO=<git url>,
# FOLD_BUDGET_MIN=<minutes>, SKIP_COMPLEX=1.
#
# What it needs: an NVIDIA GPU with CUDA 12.x and at least ~16 GB, Python
# 3.12+, ~70 GB of disk, and outbound access to pypi.org, github.com,
# files.ipd.uw.edu and files.rcsb.org.
#
# What it produces: fold-results.tar.gz, containing the designs, the
# sequences, the predictions' confidences, every score, every control, and
# timing.json with the measured cost of a fold - which is the number this run
# exists to find out even if no design passes anything.
#
# Loud and early-failing by design. It has never been run against a real GPU,
# because the container it was written in has none.

set -euo pipefail

REPO="${REPO:-https://github.com/Halty323/dq8-screen.git}"
CAMPAIGN="campaigns/dq8-binder-fold"
# Each campaign gets its own working directory. Sharing one would let a
# previous campaign's backbones sit in ./designs, where this run would
# count them, score them and fold them as if it had made them.
WORK_SUBDIR="dq8-binder-fold"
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

# ------------------------------------------------------- 5. 100 backbones
# 20 batches x 5 = 100, matching campaign.yaml, with the registered seed. The
# pilot had no seed anywhere and its ten backbones cannot be regenerated.
N_BATCHES=20
BATCH_SIZE=5
WANT_BACKBONES=$(( N_BATCHES * BATCH_SIZE ))
say "5. design $WANT_BACKBONES backbones (60-85 aa), seed 20261214"
SEED=20261214
mkdir -p "$WORK/designs"
N_BEFORE=$(count_files "$WORK/designs" -name '*.cif*')
DESIGN_T0=$(date +%s)
heartbeat_start "designing"
rfd3 design \
  inputs="$WORK/designs.json" \
  out_dir="$WORK/designs" \
  ckpt_path="$RFD3_CKPT" \
  n_batches=$N_BATCHES \
  diffusion_batch_size=$BATCH_SIZE \
  seed=$SEED \
  inference_sampler.num_timesteps=200 \
  inference_sampler.step_scale=1.5 \
  prevalidate_inputs=true \
  || { heartbeat_stop; die "rfd3 design failed"; }
heartbeat_stop
DESIGN_ELAPSED=$(( $(date +%s) - DESIGN_T0 ))
N_AFTER=$(count_files "$WORK/designs" -name '*.cif*')
N_NEW=$(( N_AFTER - N_BEFORE ))
printf 'designed %d new backbones in %dm%02ds\n' \
  "$N_NEW" $((DESIGN_ELAPSED / 60)) $((DESIGN_ELAPSED % 60))
# rfd3 has skip_existing=True, so a re-run over a full directory returns in
# seconds having done nothing, and a cost per backbone taken from that run
# measures the speed of skipping files. But a run that finished designing and
# then lost its terminal is worth resuming: refuse the TIMING, not the run,
# and only when the directory holds everything the campaign registered.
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
  echo "records timing_measured=false for this one."
else
  die "no new backbones, and only $N_AFTER of $WANT_BACKBONES on disk. rfd3
has skip_existing=True, so it skipped what is there and produced nothing new,
which means it failed rather than finished. Fix that before going on: a short
backbone set would quietly change every count in the campaign."
fi

# ---------------------------------------------------------- 6. sequences
# --write_structures 1 matters: the fold step reads its sequences off these
# CIFs, where they carry chain labels and coordinates to check against. The
# FASTA has neither, so on a four-chain input nothing in it says where the
# binder ends.
say "6. ProteinMPNN sequences (4 per backbone)"
mkdir -p "$WORK/sequences"
SEQ_T0=$(date +%s)
SEQ_OK=0
for cif in "$WORK"/designs/*.cif "$WORK"/designs/*.cif.gz; do
  [ -e "$cif" ] || continue
  if mpnn --model_type protein_mpnn \
          --checkpoint_path "$MPNN_CKPT" \
          --is_legacy_weights 1 \
          --structure_path "$cif" \
          --out_directory "$WORK/sequences" \
          --designed_chains A \
          --number_of_batches 4 \
          --seed $SEED \
          --write_fasta 1 \
          --write_structures 1; then
    SEQ_OK=$(( SEQ_OK + 1 ))
  else
    echo "note: mpnn failed on $(basename "$cif")"
  fi
done
SEQ_ELAPSED=$(( $(date +%s) - SEQ_T0 ))
# NOT '*.cif*': mpnn writes one FASTA per backbone as <name>.cif.fa, which that
# glob matched, so this counted 500 "designed structures" for 400 of them.
N_SEQ=$(count_files "$WORK/sequences" \( -name '*.cif' -o -name '*.cif.gz' \))
printf 'sequences for %d backbones in %dm%02ds: %d designed structures\n' \
  "$SEQ_OK" $((SEQ_ELAPSED / 60)) $((SEQ_ELAPSED % 60)) "$N_SEQ"
[ "$SEQ_OK" -gt 0 ] || die "ProteinMPNN produced nothing. Without this the run
would tar up a result with no sequences in it and look like it worked."
[ "$N_SEQ" -gt 0 ] || die "ProteinMPNN wrote no structures. Pass
--write_structures 1; the FASTA alone cannot say where the binder ends."

# ------------------------------------------------------- 7. the controls
# Before any scoring. The known-answer check is the only thing that has ever
# caught the two chain-mapping bugs in this pipeline, both of which gave
# confident wrong numbers and raised nothing.
say "7. known-answer check"
cd "$SRC"
python3 scripts/known_answer_check.py \
  || die "the known-answer control failed: a real receptor no longer scores
878.7 A^2 through this scorer. Nothing downstream can be trusted."

say "8. score the geometry, and test H1"
PYTHONPATH=src python3 -c "
import sys; sys.path.insert(0,'src')
from dq8screen import design
r = design.score_designs('$CAMPAIGN/campaign.yaml', '$WORK/designs')
print('scored  :', r['designs_scored'], ' refused:', r['designs_rejected'])
print('passing :', r['passing'], 'of', r['designs_scored'], '(geometry only)')
print('r(coverage, binder length):', r['confounder']['r_coverage_vs_binder_residues'],
      ' limit', r['confounder']['limit'])
h = r.get('H1_shorter_binders_spill_less')
if h:
    print()
    print('H1 - do 60-85 aa binders spill less than the pilot 90-93 aa ones?')
    print('  off-footprint median: %.1f A^2 here vs %.1f A^2 in the pilot'
          % (h['this_campaign_median_A2'], h['comparison_median_A2']))
    print('  Mann-Whitney U=%s, p=%s, rank-biserial=%s, n=%d vs %d'
          % (h['U'], h['p'], h['rank_biserial'], h['n_a'], h['n_b']))
    print('  supported at alpha 0.05:', h['supported'])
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
N_PROBED=$(count_files "$WORK/folds" -maxdepth 2 -name '*_model.cif*')
printf 'folded %d of 5 in %ds\n' "$N_PROBED" "$PROBE_ELAPSED"
[ "$N_PROBED" -gt 0 ] || die "the probe produced no model files. Either every
one early-stopped below the pLDDT threshold, or rf3 wrote somewhere else."

PER_FOLD=$(( PROBE_ELAPSED / (N_PROBED > 0 ? N_PROBED : 1) ))
PROJECTED_MIN=$(( PER_FOLD * N_TOFOLD / 60 ))
printf '\nMEASURED: %d s a fold. %d sequences projects to %d minutes.\n' \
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

# --------------------------------- 13. is the complex arm interpretable?
say "13. target control: can RF3 fold DQ8 from sequence alone?"
python3 scripts/fold_controls.py target-input "$CAMPAIGN" \
  "$WORK/fold_inputs_target.json" || die "writing the target control failed"
heartbeat_start "folding the target"
rf3 fold \
  inputs="$WORK/fold_inputs_target.json" \
  out_dir="$WORK/folds_target" \
  ckpt_path="$RF3_CKPT" \
  seed=$SEED n_recycles=10 num_steps=50 diffusion_batch_size=5 \
  skip_existing=true \
  || { heartbeat_stop; echo "note: the target control did not run"; }
heartbeat_stop
python3 scripts/fold_controls.py target-check "$CAMPAIGN" "$WORK/folds_target" \
  | tee "$WORK/target_control.txt"

# ------------------------------------------------------ 14. the complex arm
# Only for designs that already cleared the geometry thresholds and the
# monomer filter. A complex is 276 tokens against a monomer's 60-85, so
# running it on everything would spend the budget before the monomer arm
# finished. The gate is pre-registered thresholds, not a top-N ranking.
say "14. complex arm, for whatever survived"
if [ "${SKIP_COMPLEX:-0}" = 1 ]; then
  echo "SKIP_COMPLEX=1; not run"
else
  # A crash here used to be swallowed and reported as zero survivors, which
  # reads identically to the pre-registered expected outcome. It is not the
  # same thing at all, so the two are now told apart.
  if PYTHONPATH=src python3 -c "
import sys, json; sys.path.insert(0,'src')
from pathlib import Path
from dq8screen import fold
s = fold.survivors('$CAMPAIGN/campaign.yaml', mode='monomer')
Path('$WORK/survivors.json').write_text(json.dumps(s['designs'], indent=2))
print(s['count'])
" > "$WORK/survivors.count" 2> "$WORK/survivors.err"; then
    N_SURVIVORS=$(cat "$WORK/survivors.count")
  else
    N_SURVIVORS=error
    echo "THE SURVIVOR GATE FAILED TO RUN. This is not the expected zero:"
    sed 's/^/    /' "$WORK/survivors.err" | tail -20
  fi
  if [ "$N_SURVIVORS" = error ]; then
    echo "The complex arm is not run, and its absence must be reported as a"
    echo "step that did not run - not as nothing having survived."
  elif [ "${N_SURVIVORS:-0}" -eq 0 ]; then
    echo "0 sequences cleared both the geometry and the monomer filter."
    echo "Nothing to fold as a complex. This is the pre-registered expected"
    echo "outcome, not a failure of the run."
  else
    echo "$N_SURVIVORS sequence(s) cleared both the geometry and the monomer filter"
    PYTHONPATH=src python3 -c "
import sys, json; sys.path.insert(0,'src')
from pathlib import Path
from dq8screen import fold
keep = set(json.loads(Path('$WORK/survivors.json').read_text()))
fold.fold_inputs('$CAMPAIGN/campaign.yaml', '$WORK/sequences',
                 '$WORK/fold_inputs_complex_all.json', mode='complex')
doc = json.load(open('$WORK/fold_inputs_complex_all.json'))
sel = [e for e in doc if e['name'].rsplit('__',1)[0] in keep]
json.dump(sel, open('$WORK/fold_inputs_complex.json','w'), indent=2)
print(len(sel), 'complexes queued')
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
for d in r['predictions']:
    print(' ', d['design'], 'scRMSD', d['self_consistency_rmsd_A'],
          'ipTM', d['iptm'], 'iPAE', d['interface_pae_A'])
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
  'fold_seconds_this_step': $FOLD_ELAPSED,
  'predictions_on_disk': $N_FOLDED,
  'timing_measured': $DESIGN_MEASURED == 1,
}
# A resumed run skips the design step but really does measure the folds. Keep
# the earlier design numbers instead of the cost of skipping files, and keep
# this run's fold numbers instead of discarding the whole record.
if prior.get('timing_measured') and not record['timing_measured']:
    for key in ('backbones_generated_this_run', 'design_seconds',
                'design_seconds_per_backbone'):
        record[key] = prior.get(key)
    record['timing_measured'] = True
    record['design_timing_from_an_earlier_run'] = True
    print('design timing kept from the earlier run; the fold timing is this one')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
" || echo "note: could not write timing.json"

cp -r "$WORK/designs" "$WORK/sequences" "$CAMPAIGN/published/" 2>/dev/null || true
for d in folds folds_scramble folds_complex folds_target; do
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
cp "$WORK"/fold_inputs_*.json "$CAMPAIGN/published/" 2>/dev/null || true

TAR="$WORK/fold-results.tar.gz"
tar czf "$TAR" -C "$SRC" "$CAMPAIGN/published" || die "could not write the tarball"
ls -lh "$TAR"

say "done"
echo "Bring back: $TAR"
echo
echo "The number that matters even if nothing passed:"
printf '  %s s a fold on this GPU, %s.\n' "$PER_FOLD" "$PER_BACKBONE_NOTE"
echo
echo "Read $CAMPAIGN/published/target_control.txt before quoting anything"
echo "from the complex arm."
