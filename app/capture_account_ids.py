"""Write data/offline-account-ids.json from a captured S3 request.

nest_relay answers the Nest's OAuth token refresh locally
(clients3.google.com/cast/orchestration/googleoauthtoken) using the linked
account IDs of your own device. Without the file it fails closed with HTTP 503
and the Nest never gets a token. The IDs live in the client context of any S3
request captured by the proxy, in DATA_DIR/streams/<flow>-req.bin.

    python -m app.capture_account_ids            # write the file
    python -m app.capture_account_ids --list     # show candidates, change nothing
    python -m app.capture_account_ids --force    # replace an existing file

The IDs identify your Google accounts, so the file is written mode 0600, is
excluded from Git and the image build context, and is only ever echoed here
partly masked.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from app.config import data_dir
from app.bootstrap import captured_account_ids, token_response

DATA_DIR = data_dir()
OUTPUT = DATA_DIR / "offline-account-ids.json"


def mask(account_id: str) -> str:
    return account_id if len(account_id) <= 8 else f"{account_id[:4]}...{account_id[-4:]}"


def candidates(streams: Path) -> list[Path]:
    return sorted(streams.glob("*-req.bin"), key=lambda p: p.stat().st_mtime, reverse=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="show candidates without writing")
    parser.add_argument("--force", action="store_true", help="replace an existing file")
    args = parser.parse_args(argv)

    files = candidates(DATA_DIR / "streams")
    if not files:
        print(f"No captured requests in {DATA_DIR / 'streams'}. Run a voice turn through "
              "the proxy first.", file=sys.stderr)
        return 1
    found = None
    for path in files:
        try:
            ids = captured_account_ids(path.read_bytes())
        except Exception as exc:  # A truncated or unrelated capture.
            print(f"skipped  {path.name}  ({type(exc).__name__}: {exc})")
            continue
        print(f"{'ids    ' if ids else 'none   '}  {path.name}"
              + (f"  {', '.join(mask(value) for value in ids)}" if ids else ""))
        if ids and found is None:
            found = ids
            if not args.list:
                break
    if args.list:
        return 0
    if not found:
        print("No capture contained linked account IDs. Capture a full voice turn "
              "(the context travels with the request).", file=sys.stderr)
        return 1
    # Refuse to write IDs the local bootstrap would reject at request time.
    token_response(found)
    if OUTPUT.exists() and not args.force:
        print(f"{OUTPUT} already exists; pass --force to replace it.", file=sys.stderr)
        return 1
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(found, indent=2) + "\n")
    os.chmod(temporary, 0o600)
    temporary.replace(OUTPUT)
    print(f"Wrote {len(found)} account ID(s) to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
