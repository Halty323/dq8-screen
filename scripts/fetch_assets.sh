#!/usr/bin/env bash
# Download everything big BEFORE renting a GPU.
#
# The design pipeline needs ~5.7 GB of model checkpoints and ~3-4 GB of pip
# wheels. On a GPU pod both of those download while the GPU sits idle and
# bills. This script fetches them onto a volume you keep, from a box that
# costs cents an hour - a CPU-only pod, or RunPod's volume browser terminal -
# so the GPU run starts with everything already on disk.
#
#   bash fetch_assets.sh                  # into ./dq8-assets
#   bash fetch_assets.sh /workspace       # into /workspace/dq8-assets
#   bash fetch_assets.sh /workspace --pilot        # only what the pilot needs
#   bash fetch_assets.sh /workspace --checkpoints  # skip the wheels
#   bash fetch_assets.sh /workspace --wheels       # skip the checkpoints
#   bash fetch_assets.sh /workspace --only rf3     # just one checkpoint
#   bash fetch_assets.sh /workspace --force        # re-download everything
#
# Then on the GPU pod:
#
#   CKPT_DIR=/workspace/dq8-assets/checkpoints bash runpod_pilot.sh
#
# (runpod_pilot.sh also finds /workspace/dq8-assets by itself.)
#
# WORKS ON A NETWORK VOLUME THAT REFUSES CHMOD. RunPod's volumes, mounted at
# /workspace, are one such: anything that chmods a file it has just written
# dies with "Operation not permitted". So the checkpoints are fetched with
# plain curl, which does not chmod, and the one step that might - pip - is
# staged somewhere that allows it and the results copied across. Nothing here
# clones a git repository onto the volume, for the same reason.
#
# It is safe to re-run. Files already present and correct are skipped, a
# partial download is resumed, and a file of the wrong size or hash is
# replaced rather than trusted.
#
# Needs: bash, curl, sha256sum (or shasum), and for the wheels, python3+pip.
# Does NOT need: a GPU, git, a dq8-screen checkout, or root.

set -euo pipefail

say()  { printf '\n=== %s ===\n' "$*"; }
note() { printf '    %s\n' "$*"; }
die()  { printf '\nFAILED: %s\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------------ what

# name|filename|url|bytes|sha256
#
# Sizes and hashes were measured by streaming each file from the server on
# 14 Dec 2026. They are pinned here because NOTHING UPSTREAM VERIFIES THEM:
# every `RegisteredCheckpoint` in rc-foundry carries `sha256=None`, and
# `foundry install` decides a checkpoint is present by asking whether the file
# exists - not how big it is. An interrupted download therefore leaves a stub
# that `foundry install` skips forever while printing "Installation
# complete!". That happened for real on 14 Dec: a 27 MB rfd3_latest.ckpt in
# place of 2.7 GB, discovered only when the design step died, with the GPU
# already rented.
#
# The URLs are copied from the registries in the installed packages
# (rfd3/checkpoints.py, mpnn/checkpoints.py, rf3/checkpoints.py), not guessed.
# The guessable-looking pub/rfdiffusion3/rfd3_latest.ckpt is a 404.
# data/checkpoints.json in the repository holds the same table, and
# tests/test_assets.py fails if the two ever disagree.
#
# Note proteinmpnn and solublempnn are both exactly 6,681,301 bytes and are
# different files. Size alone cannot tell them apart; the hash can.
ASSET_ROWS='
rfd3|rfd3_latest.ckpt|https://files.ipd.uw.edu/pub/rfd3/rfd3_foundry_2025_12_01_remapped.ckpt|2690316669|9b3f85923e0d51e9453e15cdd2f8c666e7ce096a60577f57d11bbc54ae6d67c1
rf3|rf3_foundry_01_24_latest_remapped.ckpt|https://files.ipd.uw.edu/pub/rf3/rf3_foundry_01_24_latest_remapped.ckpt|3038876446|364ef592fd8042a9cf4176d045015190f8322f961ccca38d891b20ca578d3bb0
proteinmpnn|proteinmpnn_v_48_020.pt|https://files.ipd.uw.edu/pub/ligandmpnn/proteinmpnn_v_48_020.pt|6681301|c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd
'

PILOT_NAMES="rfd3 proteinmpnn"
ALL_NAMES="rfd3 rf3 proteinmpnn"

# ------------------------------------------------------------- arguments

DEST=""
DO_CKPT=1
DO_WHEELS=1
DO_MSAS=1
FORCE=0
WANT="$ALL_NAMES"

while [ $# -gt 0 ]; do
  case "$1" in
    --checkpoints|--checkpoints-only) DO_WHEELS=0; DO_MSAS=0 ;;
    --wheels|--wheels-only)           DO_CKPT=0; DO_MSAS=0 ;;
    --msas|--msas-only)               DO_CKPT=0; DO_WHEELS=0 ;;
    --no-msas)                        DO_MSAS=0 ;;
    --pilot)                          WANT="$PILOT_NAMES" ;;
    --only)                           shift; [ $# -gt 0 ] || die "--only needs a name"
                                      WANT="$(printf '%s' "$1" | tr ',' ' ')" ;;
    --force)                          FORCE=1 ;;
    -h|--help)                        sed -n '2,40p' "$0"; exit 0 ;;
    -*)                               die "unknown option: $1" ;;
    *)                                [ -z "$DEST" ] || die "give at most one destination"
                                      DEST="$1" ;;
  esac
  shift
done
DEST="${DEST:-$PWD}"
# What the wheelhouse is built for. Overridable so the mechanics can be
# exercised with something small; the GPU script installs this same string.
REQUIREMENT="${REQUIREMENT:-rc-foundry[rfd3]}"

[ -d "$DEST" ] || die "$DEST does not exist. Pass a directory that does, e.g. /workspace"
ASSETS="$DEST/dq8-assets"
CKPT_DIR="$ASSETS/checkpoints"
WHEEL_DIR="$ASSETS/wheels"
mkdir -p "$ASSETS" || die "cannot create $ASSETS"

# Does this filesystem allow chmod? Only the pip step cares, but find out now
# and say so, rather than discovering it 4 GB in.
CAN_CHMOD=1
_probe="$ASSETS/.chmod-probe"
if : >"$_probe" 2>/dev/null && chmod 600 "$_probe" 2>/dev/null; then
  :
else
  CAN_CHMOD=0
fi
rm -f "$_probe" 2>/dev/null || true

echo "destination:  $ASSETS"
echo "chmod here:   $([ "$CAN_CHMOD" = 1 ] && echo yes || echo 'NO - network volume, handled')"
echo "checkpoints:  $([ "$DO_CKPT" = 1 ] && echo "$WANT" || echo skipped)"
echo "pip wheels:   $([ "$DO_WHEELS" = 1 ] && echo yes || echo skipped)"
echo "alignments:   $([ "$DO_MSAS" = 1 ] && echo 'yes (3.5 MB)' || echo skipped)"

command -v curl >/dev/null 2>&1 || die "curl is not installed"

# sha256sum on Linux, shasum -a 256 on macOS. If neither, fall back to size
# alone and SAY SO - a size check still catches the truncation trap, which is
# the failure actually observed, and silently pretending to verify would be
# worse than admitting the limit.
SHA_CMD=""
if command -v sha256sum >/dev/null 2>&1; then
  SHA_CMD="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
  SHA_CMD="shasum -a 256"
fi

sha_of() { $SHA_CMD "$1" | cut -d' ' -f1; }
size_of() {
  # GNU stat, then BSD stat, then wc as a last resort.
  stat -c %s "$1" 2>/dev/null || stat -f %z "$1" 2>/dev/null || wc -c <"$1"
}

# --------------------------------------------------------- checkpoints

row_for() {
  printf '%s\n' "$ASSET_ROWS" | awk -F'|' -v n="$1" '$1 == n { print; exit }'
}

fetch_one() {
  local name="$1" row filename url want_bytes want_sha path have_bytes have_sha t0 elapsed
  row="$(row_for "$name")"
  [ -n "$row" ] || die "$name is not in this script's table"
  filename=$(printf '%s' "$row" | cut -d'|' -f2)
  url=$(printf '%s' "$row" | cut -d'|' -f3)
  want_bytes=$(printf '%s' "$row" | cut -d'|' -f4)
  want_sha=$(printf '%s' "$row" | cut -d'|' -f5)
  path="$CKPT_DIR/$filename"

  printf '\n--- %s (%s, %s bytes)\n' "$name" "$filename" "$want_bytes"

  if [ "$FORCE" = 1 ] && [ -e "$path" ]; then
    note "--force: removing the existing file"
    rm -f "$path"
  fi

  if [ -f "$path" ]; then
    have_bytes=$(size_of "$path")
    if [ "$have_bytes" = "$want_bytes" ]; then
      if [ -n "$SHA_CMD" ] && [ -n "$want_sha" ] && [ "$want_sha" != "null" ]; then
        note "already here, checking the hash of $have_bytes bytes..."
        have_sha=$(sha_of "$path")
        if [ "$have_sha" = "$want_sha" ]; then
          note "ok, hash matches"
          return 0
        fi
        note "HASH MISMATCH - this file is the right size and the wrong file."
        note "  on disk:  $have_sha"
        note "  expected: $want_sha"
        note "removing it and downloading again"
        rm -f "$path"
      else
        note "ok, right size (no hash check available)"
        return 0
      fi
    elif [ "$have_bytes" -gt "$want_bytes" ] 2>/dev/null; then
      note "on disk is LARGER than expected ($have_bytes); removing and starting over"
      rm -f "$path"
    else
      note "resuming a partial download ($have_bytes of $want_bytes bytes)"
    fi
  fi

  t0=$(date +%s)
  # -C - resumes where a partial file stopped. --retry-all-errors is not in
  # curl 7.6x; ask for it only when it is understood, so this still runs on an
  # older image.
  local retry_all=""
  if curl --help all 2>/dev/null | grep -q -- '--retry-all-errors'; then
    retry_all="--retry-all-errors"
  fi
  # No chmod anywhere in this: curl creates the file and writes to it.
  curl -fL --progress-bar --retry 5 --retry-delay 5 $retry_all \
       -C - -o "$path" "$url" \
    || die "download of $name failed. Re-run this script; it resumes."
  elapsed=$(( $(date +%s) - t0 ))

  have_bytes=$(size_of "$path")
  [ "$have_bytes" = "$want_bytes" ] \
    || die "$name came back $have_bytes bytes, expected $want_bytes. Re-run to resume."
  if [ -n "$SHA_CMD" ] && [ -n "$want_sha" ] && [ "$want_sha" != "null" ]; then
    have_sha=$(sha_of "$path")
    [ "$have_sha" = "$want_sha" ] \
      || die "$name has the right size and the wrong hash ($have_sha). Re-run with --force."
    note "downloaded and verified in ${elapsed}s"
  else
    note "downloaded in ${elapsed}s (size checked, hash not available here)"
  fi
}

if [ "$DO_CKPT" = 1 ]; then
  say "checkpoints -> $CKPT_DIR"
  [ -n "$SHA_CMD" ] || note "NOTE: no sha256sum or shasum here; checking size only."
  mkdir -p "$CKPT_DIR" || die "cannot create $CKPT_DIR"
  for n in $WANT; do fetch_one "$n"; done

  # A manifest, so the volume says what is on it without re-hashing 5.7 GB.
  {
    echo "# dq8-screen model checkpoints"
    echo "# fetched $(date -u '+%Y-%m-%dT%H:%M:%SZ') by fetch_assets.sh"
    for n in $WANT; do
      row="$(row_for "$n")"
      printf '%s\t%s\t%s\t%s\n' "$n" \
        "$(printf '%s' "$row" | cut -d'|' -f2)" \
        "$(printf '%s' "$row" | cut -d'|' -f4)" \
        "$(printf '%s' "$row" | cut -d'|' -f5)"
    done
  } >"$CKPT_DIR/MANIFEST.txt" || note "could not write MANIFEST.txt (not fatal)"
  ls -l "$CKPT_DIR"
fi

# -------------------------------------------------------------- wheels

# rc-foundry pulls in torch and about 3-4 GB of wheels. Downloading them here
# turns the GPU pod's slowest step into a local copy.
#
# THE WHEELS ONLY WORK ON A MATCHING INTERPRETER. pip resolves wheels for the
# python that runs it, so wheels fetched under python 3.11 are useless to a
# pod running 3.12. The environment is recorded next to them and the GPU
# script refuses to use a set that does not match, falling back to a normal
# install rather than failing. Fetch these from a pod using the SAME template
# as the GPU pod and they will match.
if [ "$DO_WHEELS" = 1 ]; then
  say "pip wheels -> $WHEEL_DIR"
  command -v python3 >/dev/null 2>&1 || die "python3 is not installed; use --checkpoints"
  python3 -m pip --version >/dev/null 2>&1 || die "pip is not available for python3"

  PY_TAG=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
  PLAT_TAG=$(python3 -c 'import sysconfig; print(sysconfig.get_platform())')
  note "python $PY_TAG on $PLAT_TAG"

  # pip writes wheels and, depending on version, may chmod what it unpacks. On
  # a volume that refuses chmod that fails partway. So download into a staging
  # directory that allows chmod, then copy the files across - a plain cp
  # creates new files under the umask and chmods nothing.
  if [ "$CAN_CHMOD" = 1 ]; then
    STAGE="$WHEEL_DIR"
    mkdir -p "$STAGE" || die "cannot create $STAGE"
  else
    STAGE="${TMPDIR:-/tmp}/dq8-wheels-$$"
    mkdir -p "$STAGE" || die "cannot create a staging directory at $STAGE"
    note "volume refuses chmod; staging in $STAGE and copying across"
  fi

  if [ "$FORCE" = 1 ]; then
    note "--force: clearing $WHEEL_DIR"
    rm -rf "$WHEEL_DIR"
  fi

  # --prefer-binary, not --only-binary=:all:: if some small dependency ships
  # no wheel we still want the rest, and the GPU-side install falls back to
  # the network anyway.
  python3 -m pip download --prefer-binary --dest "$STAGE" "$REQUIREMENT" \
    || die "pip download failed. The checkpoints above are still good; re-run with --wheels."

  if [ "$STAGE" != "$WHEEL_DIR" ]; then
    mkdir -p "$WHEEL_DIR" || die "cannot create $WHEEL_DIR"
    cp "$STAGE"/* "$WHEEL_DIR"/ || die "could not copy the wheels onto the volume"
    rm -rf "$STAGE"
  fi

  {
    echo "python_minor=$PY_TAG"
    echo "platform=$PLAT_TAG"
    echo "pip=$(python3 -m pip --version | cut -d' ' -f2)"
    echo "requirement=$REQUIREMENT"
    echo "fetched=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    echo "files=$(find "$WHEEL_DIR" -maxdepth 1 -type f ! -name ENVIRONMENT.txt | wc -l)"
  } >"$WHEEL_DIR/ENVIRONMENT.txt" || note "could not write ENVIRONMENT.txt (not fatal)"
  du -shL "$WHEEL_DIR" 2>/dev/null || true
fi

# ---------------------------------------------------------- alignments
# Campaign 5's complex arm needs one alignment per target chain. Tiny next to
# the checkpoints - 3.5 MB against 5.7 GB - but it comes from a host the GPU
# box may not reach, and a chain whose alignment is missing is folded
# single-sequence with NO error raised. Fetching it here means the GPU run can
# only find them or fail loudly, never quietly do without them.
if [ "$DO_MSAS" = 1 ]; then
  say "alignments for the DQ8 chains (openfold.s3.amazonaws.com)"
  MSA_SRC=""
  for candidate in "$PWD/scripts/fetch_msas.py" \
                   "$(dirname "$0")/fetch_msas.py"; do
    [ -f "$candidate" ] && { MSA_SRC="$candidate"; break; }
  done
  if [ -z "$MSA_SRC" ]; then
    note "fetch_msas.py not found beside this script; alignments skipped.
Run it from a dq8-screen checkout: python3 scripts/fetch_msas.py --assets $DEST"
  elif ! command -v python3 >/dev/null 2>&1; then
    note "python3 is not installed; alignments skipped"
  else
    # --assets only: no campaign argument, so nothing is cropped here. The
    # crop needs the campaign's own target chains and belongs with the run.
    if python3 "$MSA_SRC" --download-only --assets "$DEST" \
         $([ "$FORCE" = 1 ] && echo --force); then
      du -shL "$ASSETS/dq8-msas" 2>/dev/null || true
    else
      note "fetching the alignments failed. The checkpoints above are still
good; re-run with --msas. Without them campaign 5's complex arm cannot run."
    fi
  fi
fi

say "done"
echo "To check this volume again later, from any box, with or without"
echo "rc-foundry installed:"
echo
echo "  python3 scripts/verify_checkpoints.py $CKPT_DIR $WANT --hash"
echo
echo "On the GPU pod, point the run at this:"
echo
echo "  CKPT_DIR=$CKPT_DIR bash runpod_pilot.sh"
echo
echo "or just run runpod_pilot.sh from $DEST - it looks for dq8-assets itself."
