"""Download the Piper voices; downloads happen only during setup.

Fetches PIPER_VOICE (default en_GB-alba-medium), a Piper SKILL_VOICE, and any
PIPER_EXTRA_VOICES (comma list) into models/fast-tts. Existing files are kept.
"""

import os
from pathlib import Path
import re
from urllib.request import urlretrieve

# rhasspy/piper-voices: <lang>_<REGION>-<name>-<quality>.
PIPER_REVISION = "v1.0.0"
root = Path(__file__).resolve().parent.parent
assets = root / "models/fast-tts"
assets.mkdir(parents=True, exist_ok=True)


def piper_name(name):
    """en_US-lessac-medium however it was capitalised (EN_US-..., en_us-...)."""
    match = re.fullmatch(r"([A-Za-z]{2,3})_([A-Za-z]{2})-(.+)", name)
    return f"{match[1].lower()}_{match[2].upper()}-{match[3]}" if match else name


wanted = {os.environ.get("PIPER_VOICE", "").strip() or "en_GB-alba-medium", os.environ.get("SKILL_VOICE", ""),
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
