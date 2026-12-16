"""Piper voice names, shared by the assistant and two standalone programs.

fast_tts_worker.py (run as `python -I` in the speech venv) and
host/download-fast-tts.py cannot import the app package, so they load this
file from the app/ directory. Keep it standard library only, with no app imports.
"""

import re

# The voice that speaks when PIPER_VOICE is not set.
DEFAULT_PIPER_VOICE = "en_GB-alba-medium"


def piper_name(name):
    """en_US-lessac-medium however it was capitalised (EN_US-..., en_us-...)."""
    match = re.fullmatch(r"([A-Za-z]{2,3})_([A-Za-z]{2})-(.+)", name)
    return f"{match[1].lower()}_{match[2].upper()}-{match[3]}" if match else name
