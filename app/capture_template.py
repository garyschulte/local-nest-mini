"""Install a captured Google S3 reply as the native reply template.

In capture mode, app.s3_relay saves every Google S3 response stream to
DATA_DIR/streams/<flow>-resp.bin. Only spoken replies carry audio frames; setup
and control streams do not. This picks the newest reply that build_response
accepts, using a short silent test clip, and copies it to native-template.bin.

    python -m app.capture_template            # install the newest usable reply
    python -m app.capture_template --list     # show candidates, change nothing
    python -m app.capture_template --flow ID  # install a specific flow
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from app.native import build_response

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
TEMPLATE = Path(os.environ.get("NATIVE_TEMPLATE", str(DATA_DIR / "native-template.bin")))


def test_clip() -> bytes:
    # Same container format the assistant produces: Ogg Opus, 48 kHz mono.
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", "1",
         "-c:a", "libopus", "-b:a", "32k", "-f", "ogg", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=30)
    if result.returncode or not result.stdout.startswith(b"OggS"):
        raise RuntimeError(result.stderr.decode(errors="replace").strip() or "ffmpeg produced no Ogg audio")
    return result.stdout


def check(path: Path, clip: bytes) -> str | None:
    """None if usable as a template, otherwise the reason it is not."""
    try:
        build_response(path.read_bytes(), clip)
    except Exception as exc:  # A malformed or control-only capture.
        return f"{type(exc).__name__}: {exc}"
    return None


def candidates(streams: Path) -> list[Path]:
    return sorted(streams.glob("*-resp.bin"), key=lambda p: p.stat().st_mtime, reverse=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="show candidates without installing")
    parser.add_argument("--flow", help="install this flow id instead of the newest usable reply")
    parser.add_argument("--force", action="store_true", help="replace an existing template")
    args = parser.parse_args(argv)

    files = candidates(DATA_DIR / "streams")
    if args.flow:
        files = [p for p in files if p.name == f"{args.flow}-resp.bin"]
    if not files:
        print(f"No captured replies in {DATA_DIR / 'streams'}. Run capture mode and ask the Nest "
              "a question first.", file=sys.stderr)
        return 1
    clip = test_clip()
    chosen = None
    for path in files:
        reason = check(path, clip)
        print(f"{'usable ' if reason is None else 'skipped'}  {path.name}  {path.stat().st_size} bytes"
              + (f"  ({reason})" if reason else ""))
        if reason is None and chosen is None:
            chosen = path
            if not args.list:
                break
    if args.list:
        return 0
    if chosen is None:
        print("No captured reply contains speech audio. Ask the Nest a question that gets a "
              "spoken answer, then run this again.", file=sys.stderr)
        return 1
    if TEMPLATE.exists() and not args.force:
        print(f"{TEMPLATE} already exists; pass --force to replace it.", file=sys.stderr)
        return 1
    temporary = TEMPLATE.with_suffix(".tmp")
    shutil.copyfile(chosen, temporary)
    os.chmod(temporary, 0o600)
    temporary.replace(TEMPLATE)
    print(f"Installed {chosen.name} as {TEMPLATE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
