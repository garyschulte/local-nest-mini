"""Download the Piper voices; downloads happen only during setup.

Fetches PIPER_VOICE (default en_GB-alba-medium), a Piper SKILL_VOICE, and any
PIPER_EXTRA_VOICES (comma list) into models/fast-tts. Existing files are kept.
"""

import os
from pathlib import Path
import sys
from urllib.request import urlretrieve

# rhasspy/piper-voices: <lang>_<REGION>-<name>-<quality>.
PIPER_REVISION = "v1.0.0"
root = Path(__file__).resolve().parent.parent
assets = root / "models/fast-tts"
assets.mkdir(parents=True, exist_ok=True)

# Runs standalone (often with -I): load the shared helper from app/ by location.
sys.path.insert(0, str(root / "app"))
from piper_names import DEFAULT_PIPER_VOICE, piper_name  # noqa: E402

wanted = {os.environ.get("PIPER_VOICE", "").strip() or DEFAULT_PIPER_VOICE, os.environ.get("SKILL_VOICE", ""),
          *os.environ.get("PIPER_EXTRA_VOICES", "").split(",")}
for voice in sorted({piper_name(v.strip()) for v in wanted if v.strip().count("-") >= 2}):
    region, name, quality = voice.split("-", 2)
    base = (f"https://huggingface.co/rhasspy/piper-voices/resolve/{PIPER_REVISION}/"
            f"{region.split('_')[0]}/{region}/{name}/{quality}/{voice}.onnx")
    for suffix in (".onnx", ".onnx.json"):
        destination = assets / f"piper-{voice}{suffix}"
        if not destination.is_file():
            temporary = destination.with_name(destination.name + ".download")
            urlretrieve(base + suffix[len(".onnx"):], temporary)
            temporary.replace(destination)
        print(f"{destination.name} ready")
