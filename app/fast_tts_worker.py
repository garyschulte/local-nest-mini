"""Resident offline Piper speech, controlled by the assistant over JSON lines.

PIPER_VOICE is the default voice; a request may name another installed Piper
voice (a skill voice). Voice files live in the assets directory as
piper-<voice>.onnx and piper-<voice>.onnx.json.
"""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import re
import resource
import sys
import time

# Run with -I in its own venv: the app package is not importable and the
# script's directory is not on sys.path, so load piper_names.py beside it.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from piper_names import DEFAULT_PIPER_VOICE, piper_name  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assets = args.assets.resolve()
    os.chdir(assets)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    wire = sys.stdout

    def send(payload):
        print(json.dumps(payload, ensure_ascii=False), file=wire, flush=True)

    def piper_files(name):
        name = piper_name(name)
        model = assets / f"piper-{name}.onnx"
        config = Path(f"{model}.json")
        if re.fullmatch(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*", name) and model.is_file() and config.is_file():
            return model, config
        return None

    # Libraries may print diagnostics; stdout is reserved for the wire protocol.
    with redirect_stdout(sys.stderr):
        import numpy as np
        import soundfile as sf
        from piper import PiperVoice

        default_voice = piper_name(os.environ.get("PIPER_VOICE", "").strip() or DEFAULT_PIPER_VOICE)
        files = piper_files(default_voice)
        if files is None:
            send({"ready": False, "error": f"Piper voice {default_voice!r} is not installed in {assets}"})
            sys.exit(1)
        voices = {default_voice: PiperVoice.load(*files)}

        def voice_for(name):
            """A voice by name, loaded once; the default voice when it is not installed."""
            name = piper_name((name or default_voice).strip())
            if name not in voices:
                files = piper_files(name)
                if files is None:
                    return default_voice, voices[default_voice]
                voices[name] = PiperVoice.load(*files)
            return name, voices[name]

        def generate(text, voice):
            """Yield (sample rate, samples) chunks."""
            for chunk in voice.synthesize(text):
                yield chunk.sample_rate, chunk.audio_float_array

        # Warm the inference path before reporting readiness.
        list(generate("Hello.", voices[default_voice]))
    send({"ready": True, "engines": {"en": f"Piper / {default_voice}"}})
    if args.check:
        return

    for line in sys.stdin:
        output = None
        request = {}
        try:
            request = json.loads(line)
            text = str(request["text"]).strip()
            if not text or len(text) > 2000:
                raise ValueError("text must contain between 1 and 2000 characters")
            output = Path(request["output"])
            started = time.monotonic()
            first = None
            rate = None
            chunks = []
            with redirect_stdout(sys.stderr):
                voice_name, voice = voice_for(request.get("voice"))
                for rate, chunk in generate(text, voice):
                    if first is None:
                        first = time.monotonic() - started
                    chunks.append(chunk.reshape(-1))
            generation = time.monotonic() - started
            audio = np.concatenate(chunks)
            if not audio.size or not np.isfinite(audio).all():
                raise RuntimeError("TTS returned empty or invalid audio")
            sf.write(output, audio, rate, subtype="PCM_16")
            seconds = len(audio) / rate
            send({"ok": True, "id": request.get("id"), "engine": f"Piper / {voice_name}",
                  "language": "en", "threads": args.threads,
                  "generation_seconds": round(generation, 4), "first_chunk_seconds": round(first, 4),
                  "audio_seconds": round(seconds, 4), "rtf": round(generation / seconds, 4),
                  "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  "peak_vram_mib": 0})
        except Exception as exc:
            if output is not None:
                output.unlink(missing_ok=True)
            send({"ok": False, "id": request.get("id"), "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
