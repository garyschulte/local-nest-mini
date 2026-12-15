"""Resident offline CPU speech models, controlled by the assistant over JSON lines.

English is spoken by Piper when its voice is installed (FAST_TTS_ENGLISH=piper,
the default), otherwise by Pocket TTS. Russian is always Silero.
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assets = args.assets.resolve()
    os.chdir(assets)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    wire = sys.stdout

    def send(payload):
        print(json.dumps(payload, ensure_ascii=False), file=wire, flush=True)

    # Libraries may print diagnostics; stdout is reserved for the wire protocol.
    with redirect_stdout(sys.stderr):
        import numpy as np
        import soundfile as sf
        import torch
        from pocket_tts import TTSModel

        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        russian = torch.package.PackageImporter(str(assets / "silero-v5_6_ru.pt")).load_pickle(
            "tts_models", "model")
        russian.to("cpu")

        def piper_name(name):
            """en_US-lessac-medium however it was capitalised (EN_US-..., en_us-...)."""
            match = re.fullmatch(r"([A-Za-z]{2,3})_([A-Za-z]{2})-(.+)", name)
            return f"{match[1].lower()}_{match[2].upper()}-{match[3]}" if match else name

        def piper_files(name):
            name = piper_name(name)
            model = assets / f"piper-{name}.onnx"
            config = Path(f"{model}.json")
            if re.fullmatch(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*", name) and model.is_file() and config.is_file():
                return model, config
            return None

        wanted = os.environ.get("FAST_TTS_ENGLISH", "piper").strip().lower()
        piper_default = piper_name(os.environ.get("PIPER_VOICE", "en_GB-alba-medium").strip())
        use_piper = wanted == "piper" and piper_files(piper_default) is not None
        if wanted == "piper" and not use_piper:
            print(f"Piper voice {piper_default!r} is not installed in {assets}; using Pocket TTS",
                  file=sys.stderr)
        elif wanted not in {"piper", "pocket"}:
            print(f"FAST_TTS_ENGLISH={wanted!r} is not piper or pocket; using Pocket TTS",
                  file=sys.stderr)
        voices = {}
        if use_piper:
            from piper import PiperVoice
            voices[piper_default] = PiperVoice.load(*piper_files(piper_default))
        else:
            english = TTSModel.load_model(config=str(assets / "pocket.yaml"))
            voices["alba"] = english.get_state_for_audio_prompt(assets / "pocket-alba.safetensors")
        default_voice = piper_default if use_piper else "alba"

        def english_voice(name):
            """A voice by name, loaded once; the default voice when it is not installed."""
            name = (name or default_voice).strip()
            if use_piper:
                name = piper_name(name)
            if name not in voices:
                if use_piper:
                    files = piper_files(name)
                    if files is None:
                        return default_voice, voices[default_voice]
                    voices[name] = PiperVoice.load(*files)
                else:
                    name = name.lower()
                    path = assets / f"pocket-{name}.safetensors"
                    if not re.fullmatch(r"[a-z]+", name) or not path.is_file():
                        return default_voice, voices[default_voice]
                    voices[name] = english.get_state_for_audio_prompt(path)
            return name, voices[name]

        def engine_name(lang, voice_name):
            if lang == "ru":
                return "Silero v5.6 / Xenia"
            return f"Piper / {voice_name}" if use_piper else f"Pocket TTS 2M / {voice_name.title()}"

        def generate(text, lang, voice):
            """Yield (sample rate, samples) chunks."""
            if lang == "ru":
                with torch.inference_mode():
                    yield 24000, russian.apply_tts(text=text, speaker="xenia", sample_rate=24000,
                                                   put_accent=True, put_yo=True).numpy()
            elif lang == "en" and use_piper:
                for chunk in voice.synthesize(text):
                    yield chunk.sample_rate, chunk.audio_float_array
            elif lang == "en":
                for chunk in english.generate_audio_stream(voice, text):
                    yield 24000, chunk.detach().cpu().numpy()
            else:
                raise ValueError("lang must be en or ru")

        # Warm both inference paths before reporting readiness.
        list(generate("Привет.", "ru", None))
        list(generate("Hello.", "en", voices[default_voice]))
    send({"ready": True, "engines": {"ru": engine_name("ru", ""),
                                     "en": engine_name("en", default_voice)}})
    if args.check:
        return

    for line in sys.stdin:
        output = None
        try:
            request = json.loads(line)
            text = str(request["text"]).strip()
            lang = request["lang"]
            if not text or len(text) > 2000:
                raise ValueError("text must contain between 1 and 2000 characters")
            output = Path(request["output"])
            started = time.monotonic()
            first = None
            rate = None
            chunks = []
            with redirect_stdout(sys.stderr):
                voice_name, voice = english_voice(request.get("voice"))
                for rate, chunk in generate(text, lang, voice):
                    if first is None:
                        first = time.monotonic() - started
                    chunks.append(chunk.reshape(-1))
            generation = time.monotonic() - started
            audio = np.concatenate(chunks)
            if not audio.size or not np.isfinite(audio).all():
                raise RuntimeError("TTS returned empty or invalid audio")
            sf.write(output, audio, rate, subtype="PCM_16")
            seconds = len(audio) / rate
            send({"ok": True, "engine": engine_name(lang, voice_name),
                  "language": lang, "threads": args.threads,
                  "generation_seconds": round(generation, 4), "first_chunk_seconds": round(first, 4),
                  "audio_seconds": round(seconds, 4), "rtf": round(generation / seconds, 4),
                  "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  "peak_vram_mib": 0})
        except Exception as exc:
            if output is not None:
                output.unlink(missing_ok=True)
            send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
