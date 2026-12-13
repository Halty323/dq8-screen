#!/usr/bin/env bash
# Fetch the AutoDock Vina binary. Pinned by version; `prepare` records its
# sha256 so a campaign can refuse a payload it does not recognise.
set -euo pipefail
VERSION="${VINA_VERSION:-1.2.5}"
DEST="${1:-./bin}"
mkdir -p "$DEST"
case "$(uname -s)" in
  Linux)  ASSET="vina_${VERSION}_linux_x86_64" ;;
  Darwin) ASSET="vina_${VERSION}_mac_x86_64"   ;;
  *) echo "Unsupported platform: $(uname -s). Build Vina from source." >&2; exit 1 ;;
esac
URL="https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v${VERSION}/${ASSET}"
echo "Downloading $URL"
curl -sSL -o "$DEST/vina" "$URL"
chmod +x "$DEST/vina"
"$DEST/vina" --version
echo "sha256: $(sha256sum "$DEST/vina" 2>/dev/null || shasum -a 256 "$DEST/vina")"
