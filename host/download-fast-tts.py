"""Download the Piper voices; downloads happen only during setup.

Fetches PIPER_VOICE (default en_GB-alba-medium), a Piper SKILL_VOICE, and any
PIPER_EXTRA_VOICES (comma list) into models/fast-tts. Existing files are kept.
Each is taken from the environment, or from config/settings.env (the live
settings file), which wins as it does for the running services.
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



def setting(name):
    """name from config/settings.env if it sets it, else the environment."""
    value = os.environ.get(name, "")
    try:
        lines = (root / "config/settings.env").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        key, sep, rest = line.strip().removeprefix("export ").partition("=")
        if sep and key.strip() == name:
            rest = rest.strip()
            if rest[:1] in "\"'" and rest[-1:] == rest[:1] and len(rest) >= 2:
                rest = rest[1:-1]
            value = rest.split(" #", 1)[0].strip() if not rest.startswith("#") else ""
    return value.strip()


wanted = {setting("PIPER_VOICE") or DEFAULT_PIPER_VOICE, setting("SKILL_VOICE"),
          *setting("PIPER_EXTRA_VOICES").split(",")}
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
