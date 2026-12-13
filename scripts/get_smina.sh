#!/usr/bin/env bash
# Fetch the smina binary.
#
# smina is here for one reason: it runs AutoDock4's scoring function without
# the precomputed AutoGrid maps that AutoDock Vina's --scoring ad4 requires.
# That function has an explicit Coulombic term and a desolvation term; Vina's
# and Vinardo's have neither. smina also reimplements vina and vinardo, so a
# comparison can hold the engine constant and vary only the scoring function.
#
# Upstream ships one static Linux binary with no version tag, so the sha256
# recorded by a campaign is the only identity it has. Check it against the
# value in the campaign you are reproducing.
set -euo pipefail
DEST="${1:-./bin}"
mkdir -p "$DEST"
case "$(uname -s)" in
  Linux) ;;
  *) echo "Upstream ships a Linux binary only. Build smina from source on $(uname -s)." >&2; exit 1 ;;
esac
URL="https://sourceforge.net/projects/smina/files/smina.static/download"
echo "Downloading $URL"
curl -sSL -o "$DEST/smina" "$URL"
chmod +x "$DEST/smina"
"$DEST/smina" --version | head -1
echo "sha256: $(sha256sum "$DEST/smina" 2>/dev/null || shasum -a 256 "$DEST/smina")"
