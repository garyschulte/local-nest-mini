"""Store the Cast base config so it can be served locally.

A rebooted Nest fetches
clients3.google.com/cast/chromecast/device/baseconfig before it will accept a
voice turn, and refuses to start if it is answered with 503. The reply is
Google's global Cast configuration (protobuf wrapping JSON: receiver flags,
player versions), not per-device data, so a captured copy can be replayed.

mitmproxy already writes every flow to DATA_DIR/nest-traffic.mitm, so a capture
exists as soon as the request has been forwarded once with UPSTREAM_ALLOW set.

    python -m app.capture_baseconfig            # store the newest reply
    python -m app.capture_baseconfig --list     # show candidates, change nothing

The stored copy is a snapshot and is never refreshed; that is the point. If a
future device or firmware needs different config, capture it again.
"""

import argparse
import os
import sys
from pathlib import Path

from mitmproxy.io import FlowReader

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
FLOW_FILE = Path(os.environ.get("PROXY_FLOW_FILE", str(DATA_DIR / "nest-traffic.mitm")))
OUTPUT = Path(os.environ.get("CAST_BASECONFIG", str(DATA_DIR / "cast-baseconfig.bin")))
PATH = "/cast/chromecast/device/baseconfig"


def replies(flow_file: Path):
    """Successful base-config responses, oldest first."""
    found = []
    with flow_file.open("rb") as handle:
        for flow in FlowReader(handle).stream():
            request = getattr(flow, "request", None)
            response = getattr(flow, "response", None)
            if not request or not response:
                continue
            if request.path.split("?", 1)[0] != PATH or response.status_code != 200:
                continue
            if not response.content:
                continue
            peer = flow.client_conn.peername
            found.append((peer[0] if peer else "?", response.content))
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="show candidates without storing")
    parser.add_argument("--force", action="store_true", help="replace an existing copy")
    args = parser.parse_args(argv)

    if not FLOW_FILE.is_file():
        print(f"No proxy capture at {FLOW_FILE}.", file=sys.stderr)
        return 1
    found = replies(FLOW_FILE)
    for client, body in found:
        print(f"{len(body):>9} bytes  from {client}")
    if not found:
        print(f"No successful {PATH} reply in {FLOW_FILE}. Allow it upstream once "
              "(UPSTREAM_ALLOW=clients3.google.com/cast/chromecast) and reboot the Nest.",
              file=sys.stderr)
        return 1
    if args.list:
        return 0
    if OUTPUT.exists() and not args.force:
        print(f"{OUTPUT} already exists; pass --force to replace it.", file=sys.stderr)
        return 1
    body = found[-1][1]
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_bytes(body)
    os.chmod(temporary, 0o600)
    temporary.replace(OUTPUT)
    print(f"Stored {len(body)} bytes as {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
