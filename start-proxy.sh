#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd -P)"
: "${DATA_DIR:=$SCRIPT_DIR/data}"
: "${PROXY_CONFIG:=$SCRIPT_DIR/proxy-config}"
# 127.0.0.1 suits the network helper's DNAT. With a router-side DNS rewrite and
# an iptables REDIRECT on this host (compose.jetson.yml), use 0.0.0.0: REDIRECT
# delivers to the LAN address, not loopback.
: "${PROXY_LISTEN_HOST:=127.0.0.1}"
export DATA_DIR PROXY_CONFIG
umask 077
mkdir -p "$DATA_DIR/streams" "$DATA_DIR/tts" "$DATA_DIR/logs"

if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
  PYTHON="$SCRIPT_DIR/.venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi

exec "$PYTHON" -c 'from mitmproxy.tools.main import mitmdump; mitmdump()' \
  --mode "reverse:https://placeholder.invalid@$PROXY_LISTEN_HOST:18445" \
  --mode "reverse:http://placeholder.invalid@$PROXY_LISTEN_HOST:18081" \
  --set "confdir=$PROXY_CONFIG" \
  --set connection_strategy=lazy --emudhra-old --set upstream_cert=false \
  --set keep_host_header=true --set validate_inbound_headers=false --set flow_detail=0 \
  -s "$SCRIPT_DIR/nest_relay.py" -w "$DATA_DIR/nest-traffic.mitm"
