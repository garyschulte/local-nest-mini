#!/usr/bin/env bash
# Cache the public receiver SDK once; the Nest never fetches it upstream.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
target="$PROJECT_DIR/data/cast"
mkdir -p "$target"
temp="$(mktemp -d "$target/.sdk-XXXXXX")"
trap 'rm -rf -- "$temp"' EXIT
# Public SDK snapshots, pinned so a silent upstream change fails loudly.
# Re-pinned 2026-12-13: Google had updated the framework and castlite. The new
# framework is still CAF v3 and still has every call app/cast_receiver.html
# makes (CastReceiverContext.getInstance().start with mediaElement,
# skipPlayersLoad, disableIdleTimeout). Fail on changes.
while read -r digest path name; do
  curl --fail --location --proto '=https' --max-time 60 \
    "https://www.gstatic.com/$path" -o "$temp/$name"
  printf '%s  %s\n' "$digest" "$temp/$name" | sha256sum -c -
done <<'ASSETS'
8018e7d16cfc6d0f6a12455af9a65cbc92c6e2301ba47d105a79e358f8542811 cast/sdk/libs/caf_receiver/v3/cast_receiver_framework.js cast_receiver_framework.js
7a3f488987e895f4b0fc951b3faf1ae336c0697453e96f469af1b17c5da50ad4 external_hosted/cast_3p/js_libs/prod/castlite_js_lib.js castlite_js_lib.js
f4b42997c095b0334b3f7a25c59a9f5ee444c7027bece85f7756b8412f49c85b external_hosted/cast_3p/js_libs/prod/sizzle.js sizzle.js
ASSETS
chmod 644 "$temp/"*.js
mv -- "$temp/"*.js "$target/"
echo 'Local Cast receiver SDK ready.'
