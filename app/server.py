#!/usr/bin/env python3
"""Small HTTP service for local transcription, LLM replies, and TTS."""

import json
import atexit
import math
import os
import re
import subprocess
import threading
import tempfile
import time
import traceback
from types import SimpleNamespace
import urllib.request
import uuid
import wave
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .monitor import start_monitor
from .fast_tts import FastTTS, MODELS as FAST_TTS_MODELS
from .live_turn import LiveTurns
from .omnivoice_tts import MODEL as OMNIVOICE_MODEL_NAME
from .player import PLAYER, player_for
from . import processor
from .processor import history_state, remember_speaker, reset_history, respond, streaming_enabled
from . import clock, commands, help_topics, music, news, skills, timers, volume, weather  # noqa: F401  (they register skills)
from .reply_stream import ReplyStreams
from .omnivoice_stream import NativeStreamError, stream_lines
from .tasks import TASKS, TaskCancelled
from .telemetry import ProcessPeak
from .test_pipeline import TestPipeline
from .voice_live import enabled as voice_live_enabled

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
TTS_DIR = Path(os.environ.get("TTS_DIR", str(DATA_DIR / "tts")))
TTS_DIR.mkdir(parents=True, exist_ok=True)

STT_MODEL = Path(os.environ.get("STT_MODEL", "/app/models/stt/futo.bin"))
WHISPER_BIN = Path(os.environ.get("WHISPER_BIN", "/usr/local/bin/whisper-cli"))
WHISPER_GPU_BIN = os.environ.get("WHISPER_GPU_BIN", "")
# Optional resident whisper.cpp server (keeps the model loaded and the GPU warm).
# When it fails, transcription falls back to the CLI binaries above.
WHISPER_SERVER_URL = os.environ.get("WHISPER_SERVER_URL", "").rstrip("/")
WHISPER_SERVER_TIMEOUT = float(os.environ.get("WHISPER_SERVER_TIMEOUT", "30"))
# Greedy decoding by default: whisper-cli otherwise uses a 5-wide beam search,
# five times the decoder work for little gain on short voice commands.
STT_BEAM_SIZE = int(os.environ.get("STT_BEAM_SIZE", "1"))
STT_BEST_OF = int(os.environ.get("STT_BEST_OF", "1"))
PROJECT_DIR = Path(__file__).resolve().parent.parent
TTS_BACKEND = os.environ.get("TTS_BACKEND", "silero_pocket").lower()
FAST_TTS = FastTTS(
    os.environ.get("FAST_TTS_PYTHON", str(PROJECT_DIR / "models/fast-tts-env/bin/python")),
    os.environ.get("FAST_TTS_DIR", str(PROJECT_DIR / "models/fast-tts")),
    threads=int(os.environ.get("FAST_TTS_THREADS", "2")))
atexit.register(FAST_TTS.close)
OMNIVOICE_PYTHON = Path(os.environ.get("OMNIVOICE_PYTHON", str(PROJECT_DIR / "models/omnivoice-env/bin/python")))
OMNIVOICE_DIR = Path(os.environ.get("OMNIVOICE_DIR", str(PROJECT_DIR / "models/omnivoice")))
OMNIVOICE_REFERENCE = Path(os.environ.get("OMNIVOICE_REFERENCE", str(PROJECT_DIR / "models/omnivoice-voices/laylo-en.wav")))
OMNIVOICE_THREADS = int(os.environ.get("OMNIVOICE_THREADS", "6"))
# CPU fallback steps match the GPU setting by default (closest equivalent setup).
OMNIVOICE_STEPS_EN = int(os.environ.get("OMNIVOICE_STEPS_EN", "24"))
OMNIVOICE_STEPS_RU = int(os.environ.get("OMNIVOICE_STEPS_RU", "24"))
# GPU path: omnivoice.cpp on Vulkan, used per reply when enough VRAM is free.
OMNIVOICE_GPU = os.environ.get("OMNIVOICE_GPU", "auto").lower()  # auto | off
OMNIVOICE_GPU_BIN = Path(os.environ.get(
    "OMNIVOICE_GPU_BIN", str(PROJECT_DIR / "models/omnivoice-cpp-src/build-vulkan/omnivoice-tts")))
OMNIVOICE_GGUF_DIR = Path(os.environ.get("OMNIVOICE_GGUF_DIR", str(PROJECT_DIR / "models/omnivoice-cpp-gguf")))
OMNIVOICE_GPU_MODEL = Path(os.environ.get("OMNIVOICE_GPU_MODEL", str(OMNIVOICE_GGUF_DIR / "omnivoice-base-Q8_0.gguf")))
OMNIVOICE_GPU_CODEC = Path(os.environ.get(
    "OMNIVOICE_GPU_CODEC", str(OMNIVOICE_GGUF_DIR / "omnivoice-tokenizer-F32.gguf")))
OMNIVOICE_GPU_DEVICE = os.environ.get("OMNIVOICE_GPU_DEVICE", "Vulkan0")
OMNIVOICE_GPU_STEPS = int(os.environ.get("OMNIVOICE_GPU_STEPS", "24"))
# Q8_0 peaked at 1.3-1.6 GiB of VRAM in benchmarks; require more than 1.7 GiB free.
OMNIVOICE_GPU_MIN_FREE_MIB = float(os.environ.get("OMNIVOICE_GPU_MIN_FREE_MIB", "1740"))  # 1.7 GiB
DRM_ROOT = Path("/sys/class/drm")
OMNIVOICE_LOCK = threading.Lock()
PC_IP = os.environ.get("PC_IP", "127.0.0.1")
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", f"http://{PC_IP}/tts").rstrip("/")
LISTEN_HOST = os.environ.get("LISTEN_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "8099"))
STT_THREADS = int(os.environ.get("STT_THREADS", "6"))
# ffmpeg defaults to ~30 threads on this CPU; the unit caps tasks, and these
# clips are tiny. One decoder/filter thread keeps each call at ~6 threads.
FFMPEG_THREADS = ("-threads", "1", "-filter_threads", "1")
MAX_BODY = int(os.environ.get("MAX_BODY", str(32 * 1024 * 1024)))
PLAYER_ENABLED = os.environ.get("PLAYER_ENABLED", "0").lower() in {"1", "true", "yes"}
OUTPUT_MODE = os.environ.get("OUTPUT_MODE", "cast").lower()
NATIVE_BITRATE = os.environ.get("NATIVE_BITRATE", "32k")
NATIVE_TEMPLATE = Path(os.environ.get("NATIVE_TEMPLATE", str(DATA_DIR / "native-template.bin")))
MONITOR_HOST = os.environ.get("MONITOR_HOST", "127.0.0.1")
MONITOR_PORT = int(os.environ.get("MONITOR_PORT", "53412"))
MONITOR_ENABLED = os.environ.get("MONITOR_ENABLED", "1").lower() in {"1", "true", "yes"}
LOG_PATH = DATA_DIR / "logs" / "proxy-events.jsonl"
CAST_SDK_FILES = ("cast_receiver_framework.js", "castlite_js_lib.js", "sizzle.js")


def _stop_process(proc) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=1)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run(cmd, *, timeout, stdin=None, task_id=None, memory=None, gpu=False):
    TASKS.check(task_id)
    argv = [str(part) for part in cmd]
    if not task_id and memory is None:
        return subprocess.run(
            argv,
            input=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    peak = ProcessPeak(proc.pid, gpu=gpu) if memory is not None else None
    TASKS.register_process(task_id, proc)
    try:
        if stdin is not None:
            proc.stdin.write(stdin)
            proc.stdin.close()
            proc.stdin = None
        deadline = time.monotonic() + timeout
        while True:
            TASKS.check(task_id)
            if peak is not None:
                peak.sample()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _stop_process(proc)
                raise subprocess.TimeoutExpired(argv, timeout)
            try:
                stdout, stderr = proc.communicate(timeout=min(.05 if peak else .2, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        TASKS.check(task_id)
        return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)
    except BaseException:
        _stop_process(proc)
        raise
    finally:
        if peak is not None:
            memory.update(peak.metrics)
        TASKS.unregister_process(task_id, proc)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None and not pipe.closed:
                pipe.close()


def _audio_duration(path: Path, task_id: str | None = None) -> float:
    TASKS.check(task_id)
    try:
        with wave.open(str(path), "rb") as audio:
            return audio.getnframes() / audio.getframerate()
    except (OSError, EOFError, wave.Error):
        pass
    result = _run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        timeout=15,
        task_id=task_id,
    )
    try:
        return float(result.stdout.decode().strip())
    except ValueError:
        return 0.0


def _prepare_audio(source: Path, destination: Path, task_id: str | None = None):
    result = _run(
        ["ffmpeg", "-v", "error", "-y", *FFMPEG_THREADS, "-i", source, "-ar", "16000",
         "-ac", "1", "-f", "wav", destination],
        timeout=60,
        task_id=task_id,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip() or "audio conversion failed")


def _multipart(fields: dict, filename: str, content: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                 'Content-Type: audio/wav\r\n\r\n'.encode() + content + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _transcribe_server(wav: Path, lang: str, audio_ctx: int, task_id: str | None) -> str | None:
    """Transcribe with the resident whisper-server; None means fall back to the CLI."""
    TASKS.check(task_id)
    body, content_type = _multipart({
        "language": lang, "audio_ctx": audio_ctx, "beam_size": STT_BEAM_SIZE,
        "best_of": STT_BEST_OF, "no_timestamps": "true", "response_format": "json",
    }, wav.name, wav.read_bytes())
    request = urllib.request.Request(f"{WHISPER_SERVER_URL}/inference", data=body,
                                     headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=WHISPER_SERVER_TIMEOUT) as response:
            payload = json.loads(response.read())
        text = payload["text"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"kind": "whisper_server_failed", "error": str(exc)[-500:]}), flush=True)
        return None
    TASKS.check(task_id)
    return " ".join(line.strip() for line in str(text).splitlines() if line.strip())


def transcribe_audio(source: Path, lang: str = "auto", task_id: str | None = None) -> str:
    if not STT_MODEL.is_file():
        raise RuntimeError(f"STT model missing: {STT_MODEL}")
    started = time.monotonic()
    memory = {} if task_id else None
    with tempfile.TemporaryDirectory(prefix="stt-") as temp:
        temp = Path(temp)
        wav = temp / "input.wav"
        _prepare_audio(source, wav, task_id)
        duration = _audio_duration(wav, task_id)
        audio_ctx = min(1500, max(64, math.ceil(duration * 50) + 64)) if duration else 1500
        lang = (lang or "auto").lower()
        if lang not in {"auto", "en", "ru"}:
            raise ValueError("lang must be auto, en, or ru")
        if WHISPER_SERVER_URL:
            text = _transcribe_server(wav, lang, audio_ctx, task_id)
            if text is not None:
                if task_id:
                    elapsed = time.monotonic() - started
                    TASKS.start(task_id, "transcribe", metrics={
                        "local": True, "backend": "whisper-server", "audio_seconds": duration,
                        "first_chunk_seconds": elapsed, "total_seconds": elapsed,
                    })
                return text
        args = ["-m", STT_MODEL, "-l", lang, "-t", STT_THREADS, "-nt", "-np",
                "-bs", STT_BEAM_SIZE, "-bo", STT_BEST_OF,
                "--audio-ctx", str(audio_ctx), "-f", wav]
        result = None
        if WHISPER_GPU_BIN:
            try:
                result = _run([WHISPER_GPU_BIN, *args], timeout=10, task_id=task_id,
                              memory=memory, gpu=True)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if result is None or result.returncode:
            memory = {} if task_id else None
            result = _run([WHISPER_BIN, *args], timeout=300, task_id=task_id, memory=memory)
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace").strip() or "whisper failed")
        lines = []
        for line in result.stdout.decode(errors="replace").splitlines():
            line = line.strip()
            if line and not line.startswith(("whisper_", "system_info:", "main:")):
                lines.append(line)
        text = " ".join(lines).strip()
        if task_id:
            elapsed = time.monotonic() - started
            TASKS.start(task_id, "transcribe", metrics={
                "local": True, "audio_seconds": duration, "first_chunk_seconds": elapsed,
                "total_seconds": elapsed, **memory,
            })
        return text or ""


def _has_cyrillic(text):
    return any("\u0400" <= char <= "\u04ff" for char in text)


def _omnivoice_ready():
    return OMNIVOICE_PYTHON.is_file() and OMNIVOICE_REFERENCE.is_file() and all(
        (OMNIVOICE_DIR / name).is_file() for name in (
            "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
            "audio_tokenizer/config.json", "audio_tokenizer/model.safetensors",
            "audio_tokenizer/preprocessor_config.json"))


def _omnivoice_gpu_ready():
    return (OMNIVOICE_GPU != "off" and os.access(OMNIVOICE_GPU_BIN, os.X_OK)
            and OMNIVOICE_GPU_MODEL.is_file() and OMNIVOICE_GPU_CODEC.is_file()
            and OMNIVOICE_REFERENCE.is_file())


def _gpu_free_vram_mib(root=None):
    """Free VRAM of the GPU with the most VRAM (the discrete card), from amdgpu sysfs.

    Two small file reads (~50 µs). None when no card reports VRAM.
    """
    best = None
    for card in Path(root or DRM_ROOT).glob("card*"):
        if not card.name[4:].isdigit():
            continue  # connector entries such as card1-DP-1
        try:
            total = int((card / "device/mem_info_vram_total").read_text())
            used = int((card / "device/mem_info_vram_used").read_text())
        except (OSError, ValueError):
            continue
        if best is None or total > best[0]:
            best = (total, used)
    return None if best is None else (best[0] - best[1]) / 1048576


# OmniVoice's non-verbal tags, plus any other bracketed ASCII markup an LLM may emit.
SOUND_TAG = re.compile(r"\s*\[[A-Za-z][A-Za-z0-9_-]*\]")


def _strip_sound_tags(text):
    text = SOUND_TAG.sub(" ", text)
    text = re.sub(r"\s+([,.!?;:…])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _synthesize_omnivoice_gpu(text, lang, output, task_id, free_mib):
    """Run omnivoice.cpp on Vulkan; return its metrics or raise."""
    from .omnivoice_tts import REFERENCE_TEXT
    reference_rvq = OMNIVOICE_REFERENCE.with_suffix(".rvq")
    memory = {}
    with tempfile.TemporaryDirectory(prefix="omnivoice-gpu-") as temp:
        ref_text = Path(temp) / "reference.txt"
        ref_text.write_text(REFERENCE_TEXT)
        reference = (["--ref-rvq", reference_rvq] if reference_rvq.is_file()
                     else ["--ref-wav", OMNIVOICE_REFERENCE])
        started = time.monotonic()
        result = _run([
            OMNIVOICE_GPU_BIN, "--device", OMNIVOICE_GPU_DEVICE,
            "--model", OMNIVOICE_GPU_MODEL, "--codec", OMNIVOICE_GPU_CODEC,
            "--lang", lang, *reference, "--ref-text", ref_text,
            "--seed", "1234", "--steps", OMNIVOICE_GPU_STEPS, "-o", output,
        ], timeout=120, stdin=text.encode(), task_id=task_id, memory=memory, gpu=True)
        wall = time.monotonic() - started
    log = (result.stdout + result.stderr).decode(errors="replace")
    if result.returncode or not output.is_file() or output.stat().st_size <= 44:
        raise RuntimeError(log.strip()[-2000:] or "OmniVoice GPU generation failed")
    synth = re.search(r"\[Perf\] Total ([\d.]+) ms", log)
    audio = re.findall(r"Post-proc: .*\(([\d.]+)s at", log)
    generation = float(synth.group(1)) / 1000 if synth else wall
    audio_seconds = sum(float(value) for value in audio)
    return dict(backend="omnivoice-vulkan", engine="omnivoice.cpp / Vulkan", device=OMNIVOICE_GPU_DEVICE,
                precision="Q8_0 transformer / F32 codec", language=lang, steps=OMNIVOICE_GPU_STEPS,
                load_seconds=round(wall - generation, 3), generation_seconds=round(generation, 3),
                audio_seconds=round(audio_seconds, 3),
                rtf=round(generation / audio_seconds, 3) if audio_seconds else None,
                vram_free_mib=round(free_mib), **memory)


def _synthesize_omnivoice(text, lang, output, task_id, cpu_only_reason=None):
    if not _omnivoice_ready():
        raise RuntimeError("OmniVoice environment, model or voice reference missing; run host/setup-omnivoice.sh")
    text = _strip_sound_tags(text)
    if not text:
        raise ValueError("text must contain speech, not only sound tags")
    if task_id:
        TASKS.start(task_id, "tts", engine="OmniVoice")
    while not OMNIVOICE_LOCK.acquire(timeout=.2):
        TASKS.check(task_id)
    try:
        TASKS.check(task_id)
        # Probe VRAM after the lock, right before running: a game may have started meanwhile.
        gpu_ready = not cpu_only_reason and _omnivoice_gpu_ready()
        free = _gpu_free_vram_mib() if gpu_ready else None
        if not gpu_ready:
            cpu_reason = cpu_only_reason or "GPU disabled or not set up"
        elif free is None:
            cpu_reason = "no VRAM information"
        else:
            cpu_reason = f"{free:.0f} MiB VRAM free, need more than {OMNIVOICE_GPU_MIN_FREE_MIB:.0f}"
        if free is not None and free > OMNIVOICE_GPU_MIN_FREE_MIB:
            if task_id:
                TASKS.start(task_id, "tts", engine="OmniVoice GPU (Vulkan)")
            try:
                report = _synthesize_omnivoice_gpu(text, lang, output, task_id, free)
                if task_id:
                    TASKS.start(task_id, "tts", metrics=report)
                return output
            except TaskCancelled:
                raise
            except Exception as exc:
                output.unlink(missing_ok=True)
                cpu_reason = f"GPU failed: {str(exc).strip().splitlines()[-1] if str(exc).strip() else type(exc).__name__}"
                print(json.dumps({"kind": "omnivoice_gpu_failed", "error": str(exc)[-2000:]}), flush=True)
        if task_id:
            TASKS.start(task_id, "tts", engine="OmniVoice CPU", cpu_reason=cpu_reason)
        result = _run([
            OMNIVOICE_PYTHON, Path(__file__).with_name("omnivoice_tts.py"),
            "--model-dir", OMNIVOICE_DIR, "--reference", OMNIVOICE_REFERENCE,
            "--text", text, "--output", output, "--lang", lang,
            "--threads", OMNIVOICE_THREADS,
            "--steps", OMNIVOICE_STEPS_RU if lang == "ru" else OMNIVOICE_STEPS_EN,
        ], timeout=600, task_id=task_id)
        if result.returncode or not output.is_file():
            detail = result.stderr.decode(errors="replace").strip()[-4000:]
            raise RuntimeError(detail or "OmniVoice generation failed")
        report = json.loads(result.stdout.decode().strip().splitlines()[-1])
        if task_id:
            TASKS.start(task_id, "tts", metrics=report)
        return output
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    finally:
        OMNIVOICE_LOCK.release()


def pitch_filter(semitones: float, rate: int) -> str:
    """ffmpeg filter shifting pitch by semitones while keeping the speed:
    resample to change pitch and tempo together, then undo the tempo."""
    factor = 2 ** (semitones / 12)
    return f"asetrate={round(rate * factor)},aresample={rate},atempo={1 / factor:.6f}"


def shift_pitch(path: Path, semitones: float, task_id=None) -> None:
    """Shift a WAV's pitch in place. On failure the unshifted speech is kept."""
    with wave.open(str(path), "rb") as source:
        rate = source.getframerate()
    shifted = path.with_name(path.stem + "-pitch.wav")
    try:
        result = _run(["ffmpeg", "-v", "error", "-y", *FFMPEG_THREADS, "-i", path,
                       "-af", pitch_filter(semitones, rate), "-c:a", "pcm_s16le", shifted],
                      timeout=30, task_id=task_id)
        if result.returncode or not shifted.is_file():
            raise RuntimeError(result.stderr.decode(errors="replace").strip() or "ffmpeg failed")
        shifted.replace(path)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"kind": "pitch_shift_failed", "error": str(exc)[-300:]}), flush=True)
    finally:
        shifted.unlink(missing_ok=True)


def synthesize(text: str, lang: str = "en", task_id: str | None = None, *, cpu_only_reason=None) -> Path:
    text = text.strip()
    if not text:
        raise ValueError("text must not be empty")
    if len(text) > 2000:
        raise ValueError("text is too long (max 2000 characters)")
    lang = (lang or "en").lower()
    if lang == "auto":
        lang = "ru" if _has_cyrillic(text) else "en"
    if lang not in {"en", "ru"}:
        raise ValueError("lang must be en or ru")
    output = TTS_DIR / f"reply-{uuid.uuid4().hex}.wav"
    started = time.monotonic()
    if TTS_BACKEND == "silero_pocket":
        text = _strip_sound_tags(text)
        if not text:
            raise ValueError("text must contain speech, not only sound tags")
        TASKS.check(task_id)
        if task_id:
            TASKS.start(task_id, "tts", engine=FAST_TTS.model(lang))
        report = FAST_TTS.synthesize(text, lang, output, check=lambda: TASKS.check(task_id),
                                     voice=skills.voice_for(task_id) if lang == "en" else None)
        semitones = skills.pitch_for(task_id)
        if semitones:
            shift_pitch(output, semitones, task_id)
        if task_id:
            TASKS.start(task_id, "tts", engine=report["engine"], metrics=report)
    elif TTS_BACKEND != "omnivoice":
        raise RuntimeError(f"Unknown TTS_BACKEND: {TTS_BACKEND}")
    elif cpu_only_reason:
        _synthesize_omnivoice(text, lang, output, task_id, cpu_only_reason)
    else:
        _synthesize_omnivoice(text, lang, output, task_id)
    output.chmod(0o644)
    if task_id:
        detail = TASKS.detail(task_id, "tts")
        metrics = detail.get("metrics", {})
        elapsed = time.monotonic() - started
        metrics.update(local=True, total_seconds=elapsed, first_chunk_seconds=elapsed)
        TASKS.start(task_id, "tts", metrics=metrics)
    return output


def tts_urls(path: Path):
    return {
        "audio_path": str(path),
        "audio_url": f"{PUBLIC_BASE_URL}/{path.name}",
        "audio_local_url": f"http://127.0.0.1:{LISTEN_PORT}/tts/{path.name}",
    }


def transcode_ogg(source: Path, task_id: str | None = None) -> Path:
    output = source.with_suffix(".ogg")
    result = _run(
        ["ffmpeg", "-v", "error", "-y", *FFMPEG_THREADS, "-i", source, "-c:a", "libopus",
         "-b:a", NATIVE_BITRATE, "-ar", "48000", "-ac", "1", "-f", "ogg", output],
        timeout=60,
        task_id=task_id,
    )
    if result.returncode or not output.is_file():
        output.unlink(missing_ok=True)
        detail = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(detail or "Opus conversion failed")
    output.chmod(0o644)
    return output


@lru_cache(maxsize=4)
def _native_line_streaming(binary):
    try:
        result = subprocess.run([str(binary), "--help"], capture_output=True, timeout=5)
        return b"--stream-by-line" in result.stdout + result.stderr
    except (OSError, subprocess.TimeoutExpired):
        return False


def synthesize_lines(next_line, lang, task_id):
    """Synthesize each incoming sentence with resident models or the legacy GPU path."""
    from .omnivoice_tts import REFERENCE_TEXT
    pending = []
    cpu_reason = None
    def speech_line(extra_stop=None):
        while True:
            line = next_line(extra_stop)
            if line is None:
                return None
            text = _strip_sound_tags(line)
            if text:
                return text
    if TTS_BACKEND == "silero_pocket":
        while (text := speech_line()) is not None:
            TASKS.check(task_id)
            yield text, synthesize(text, lang, task_id)
        return
    while not OMNIVOICE_LOCK.acquire(timeout=.1):
        TASKS.check(task_id)
    try:
        TASKS.check(task_id)
        free = _gpu_free_vram_mib() if _omnivoice_gpu_ready() else None
        if (free is not None and free > OMNIVOICE_GPU_MIN_FREE_MIB
                and _native_line_streaming(str(OMNIVOICE_GPU_BIN))):
            reference_rvq = OMNIVOICE_REFERENCE.with_suffix(".rvq")
            reference = (["--ref-rvq", reference_rvq] if reference_rvq.is_file()
                         else ["--ref-wav", OMNIVOICE_REFERENCE])
            with tempfile.TemporaryDirectory(prefix="omnivoice-stream-") as temp:
                ref_text = Path(temp) / "reference.txt"
                ref_text.write_text(REFERENCE_TEXT)
                command = [OMNIVOICE_GPU_BIN, "--device", OMNIVOICE_GPU_DEVICE,
                           "--model", OMNIVOICE_GPU_MODEL, "--codec", OMNIVOICE_GPU_CODEC,
                           "--lang", lang if lang != "auto" else "none", *reference,
                           "--ref-text", ref_text, "--seed", "1234", "--steps", OMNIVOICE_GPU_STEPS,
                           "--stream-by-line", "--format", "wav16", "-o", "-"]
                TASKS.start(task_id, "tts", engine="OmniVoice GPU (native line stream)",
                            vram_free_mib=round(free))
                memory = {}
                try:
                    yield from stream_lines(command, speech_line, store=TASKS, task_id=task_id,
                                            output_dir=TTS_DIR, memory=memory)
                    TASKS.start(task_id, "tts", metrics={"local": True, **memory})
                    return
                except NativeStreamError as exc:
                    pending = exc.pending
                    cpu_reason = str(exc)
    finally:
        OMNIVOICE_LOCK.release()
    while True:
        line = pending.pop(0) if pending else speech_line()
        if line is None:
            return
        TASKS.check(task_id)
        text = _strip_sound_tags(line)
        path = synthesize(text, lang, task_id, cpu_only_reason=cpu_reason)
        yield line, path


def _wants_play(data, query):
    value = data.get("play", query.get("play", ["0"])[0])
    return str(value).lower() in {"1", "true", "yes"}


def _streams_native_reply(*, acknowledged=False):
    if OUTPUT_MODE != "native":
        return False
    cast_ready = (acknowledged and PLAYER_ENABLED and PLAYER.available()
                  and all((DATA_DIR / "cast" / name).is_file() for name in CAST_SDK_FILES))
    return streaming_enabled(default=cast_ready)


def _task_id(query, data=None):
    raw = (data or {}).get("task_id") or query.get("task_id", [""])[0]
    raw = str(raw or "").strip()
    return raw[:200] or None


def announce(text, lang="en", speaker=None, task_id=None):
    """Speak on a speaker unprompted, over Cast, in any OUTPUT_MODE.

    Voice turns can only answer a question; this is the only way to start
    speaking on our own, which timers and alarms need. speaker is an IP
    address or Cast name; None is the default (first of CAST_HOSTS).
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("text is required")
    if not PLAYER_ENABLED:
        raise RuntimeError("Cast playback is disabled; set PLAYER_ENABLED=1")
    task_id = _ensure_task(task_id, source="announce", speaker=speaker or "default")
    TASKS.start(task_id, "tts", text=text, lang=lang)
    audio = synthesize(text, lang, task_id)
    urls = tts_urls(audio)
    TASKS.finish(task_id, "tts", audio_url=urls["audio_url"])
    TASKS.start(task_id, "output", transport="cast", speaker=speaker or "default")
    try:
        played = player_for(speaker).play(urls["audio_url"], task_id)
    except TaskCancelled as exc:
        TASKS.stage(task_id, "output", "interrupted", error=str(exc))
        raise
    except Exception as exc:
        _fail(task_id, "output", exc)
        raise
    TASKS.finish(task_id, "output", **played)
    return {"text": text, "lang": lang, "speaker": speaker or "default",
            "task_id": task_id, **urls, "player": played}


def _ensure_task(task_id, **meta):
    task_id = task_id or uuid.uuid4().hex
    if not TASKS.exists(task_id):
        TASKS.create(task_id, **meta)
        TASKS.finish(task_id, "received", **meta)
    return task_id


def _fail(task_id, stage, exc):
    TASKS.fail(task_id, stage, f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())


def _output(task_id, result, data, query):
    if OUTPUT_MODE == "native":
        TASKS.start(task_id, "output", transport="native")
        return
    if not _wants_play(data, query):
        TASKS.skip(task_id, "output", reason="play=false")
        return
    TASKS.start(task_id, "output", transport="cast")
    try:
        player = PLAYER.play(result["audio_url"], task_id)
    except TaskCancelled as exc:
        TASKS.stage(task_id, "output", "interrupted", error=str(exc))
        raise
    except Exception as exc:
        _fail(task_id, "output", exc)
        raise
    result["player"] = player
    TASKS.finish(task_id, "output", **player)


STREAMS = ReplyStreams(TASKS, respond=respond, synthesize=synthesize_lines,
                       transcode=transcode_ogg, duration=_audio_duration, urls=tts_urls, player=PLAYER)


def _speak_pcm(text, lang, task_id):
    path = synthesize(text, lang, task_id)
    try:
        output = _run(["ffmpeg", "-v", "error", *FFMPEG_THREADS, "-i", path,
                       "-ac", "1", "-ar", "24000", "-f", "s16le", "pipe:1"],
                      timeout=15, task_id=task_id)
        if output.returncode:
            raise RuntimeError("Could not convert speech to PCM")
        return output.stdout
    finally:
        path.unlink(missing_ok=True)


LIVE_TURNS = LiveTurns(TASKS, PLAYER, PUBLIC_BASE_URL, transcribe_audio, _speak_pcm)


class Handler(BaseHTTPRequestHandler):
    server_version = "local-nest-mini/1"

    def _json(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _body(self) -> bytes:
        try:
            length = int(self.headers.get("content-length", "0"))
        except ValueError:
            raise ValueError("invalid content-length")
        if length < 0 or length > MAX_BODY:
            raise ValueError("request body is too large")
        return self.rfile.read(length)

    def _query(self):
        return parse_qs(urlparse(self.path).query)

    def _voice_chunks(self):
        remaining = MAX_BODY
        while True:
            header = self.rfile.readline(32)
            if not header:
                raise EOFError("Voice capture disconnected")
            if not re.fullmatch(rb"[0-9a-fA-F]+\r\n", header):
                raise ValueError("Invalid voice chunk header")
            size = int(header, 16)
            if size > remaining or size % 2:
                raise ValueError("Invalid voice chunk size")
            chunk = self.rfile.read(size)
            if len(chunk) != size or self.rfile.read(2) != b"\r\n":
                raise EOFError("Voice capture ended inside a chunk")
            if not size:
                return
            remaining -= size
            yield chunk

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            fast = TTS_BACKEND == "silero_pocket"
            tts_ready = FAST_TTS.available() if fast else _omnivoice_ready()
            checks = {
                "stt_model": STT_MODEL.is_file(),
                "whisper": WHISPER_BIN.is_file(),
                "tts": tts_ready,
                "tts_backend": TTS_BACKEND,
                # Informational (a string, so it never fails the check): CPU covers an absent GPU.
                "tts_gpu": "not used" if fast else ("ready" if _omnivoice_gpu_ready() else "unavailable"),
                "tts_backend_supported": TTS_BACKEND in {"silero_pocket", "omnivoice"},
                "russian_tts": tts_ready,
                "tts_dir": TTS_DIR.is_dir(),
                "player": ((PLAYER_ENABLED and PLAYER.available()) if streaming_enabled() and OUTPUT_MODE == "native"
                           else OUTPUT_MODE != "cast" or (not PLAYER_ENABLED) or PLAYER.available()),
                "output_mode": OUTPUT_MODE,
                "voice_live": "configured" if voice_live_enabled() else "disabled",
                "native_template": OUTPUT_MODE != "native" or NATIVE_TEMPLATE.is_file(),
            }
            self._json(200 if all(checks.values()) else 503,
                       {"ok": all(checks.values()), "checks": checks})
            return
        if path == "/timers":
            now = timers.TIMERS.clock()
            self._json(200, {
                "timers": [{"name": timer.name, "kind": timer.kind, "seconds": timer.seconds,
                            "remaining": round(max(0.0, timer.deadline - now), 1)}
                           for timer in timers.TIMERS.active()],
                "ringing": [timer.label() for timer in timers.TIMERS.ringing()],
                "speakers": [speaker or "default" for speaker in timers.TIMERS.speakers()],
            })
            return
        if path == "/memory":
            self._json(200, {**history_state(), "skills": skills.names()})
            return
        if path == "/context":
            # What the model is sent before the next question, word for word.
            self._json(200, processor.context_snapshot())
            return
        if path == "/commands":
            # The in-memory command log, oldest first; ?minutes=5 or ?last=3 narrows it.
            query = parse_qs(urlparse(self.path).query)
            try:
                minutes = float(query["minutes"][0]) if "minutes" in query else None
                last = int(query["last"][0]) if "last" in query else None
            except ValueError:
                self._json(400, {"error": "minutes and last must be numbers"})
                return
            self._json(200, {"commands": skills.recent_commands(
                count=last, seconds=minutes * 60 if minutes is not None else None)})
            return
        if path == "/models":
            self._json(200, {
                "stt": str(STT_MODEL),
                "tts_backend": TTS_BACKEND,
                "tts_en": FAST_TTS.model("en") if TTS_BACKEND == "silero_pocket" else OMNIVOICE_MODEL_NAME,
                "tts_ru": FAST_TTS.model("ru") if TTS_BACKEND == "silero_pocket" else OMNIVOICE_MODEL_NAME,
            })
            return
        if path == "/tasks":
            self._json(200, {"tasks": TASKS.snapshot()})
            return
        if match := re.fullmatch(r"/tts/live/([0-9a-f]{32})\.mp3", path):
            stream = LIVE_TURNS.get(match[1])
            if stream is None:
                self._json(404, {"error": "Voice stream unavailable"})
                return
            self.send_response(200)
            self.send_header("content-type", "audio/mpeg")
            self.send_header("access-control-allow-origin", "*")
            self.send_header("cache-control", "no-store")
            self.send_header("connection", "close")
            self.end_headers()
            self.close_connection = True
            self.connection.settimeout(10)
            try:
                for audio in stream.read():
                    self.wfile.write(audio)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            return
        if path.startswith("/tts/"):
            name = Path(path[5:]).name
            audio = TTS_DIR / name
            if name != path[5:] or not audio.is_file() or audio.suffix.lower() != ".wav":
                self._json(404, {"error": "not found"})
                return
            body = audio.read_bytes()
            self.send_response(200)
            self.send_header("content-type", "audio/wav")
            self.send_header("access-control-allow-origin", "*")
            self.send_header("content-length", str(len(body)))
            self.send_header("cache-control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        self._json(200, {
            "service": "local-nest-mini processor",
            "endpoints": ["/health", "/models", "/memory", "/context", "/process", "/transcribe", "/turn", "/speak", "/answer", "/task/start", "/task/output", "/tasks"],
        })

    def do_POST(self):
        task_id = None
        stage = "request"
        try:
            query = self._query()
            path = urlparse(self.path).path
            if path == "/voice/live":
                task_id = _task_id(query)
                lang = query.get("lang", ["auto"])[0]
                if (not voice_live_enabled() or self.client_address[0] != "127.0.0.1"
                        or not re.fullmatch(r"[0-9a-f]{32}", task_id or "")
                        or lang not in {"auto", "en", "ru"}
                        or self.headers.get("transfer-encoding") != "chunked"):
                    self._json(400, {"error": "Invalid local voice capture"})
                    return
                self.connection.settimeout(15)
                LIVE_TURNS.run(task_id, self._voice_chunks(), lang,
                               lambda: self._json(202, {"task_id": task_id}))
                return
            raw = self._body()
            data = json.loads(raw or b"{}") if path not in {"/transcribe", "/turn"} else {}
            task_id = _task_id(query, data)
            if path == "/task/cancel":
                if not task_id:
                    raise ValueError("task_id is required")
                music.MUSIC.on_delivered(task_id)
                # Remember cancellation even if the S3 worker is still waiting
                # for its model lock and has not sent /task/start yet.
                if not TASKS.exists(task_id):
                    TASKS.create(task_id, source="nest")
                TASKS.cancel(task_id)
                if stream := LIVE_TURNS.get(task_id):
                    threading.Thread(target=PLAYER.stop, args=(stream.url,), daemon=True).start()
                self._json(200, {"task_id": task_id, "interrupted": True})
                return
            if path == "/task/start":
                meta = dict(data)
                meta.pop("task_id", None)
                created = meta.pop("received", None)
                task_id = _ensure_task(task_id, created=created, source="nest", **meta)
                TASKS.finish(task_id, "received", **meta)
                TASKS.check(task_id)
                self._json(200, {"task_id": task_id})
                return
            if path == "/task/output":
                task_id = _ensure_task(task_id, source="nest")
                meta = dict(data)
                meta.pop("task_id", None)
                error = meta.pop("error", None)
                timing = {key: meta[key] for key in ("endpoint_to_native_ms", "speech_to_native_ms")
                          if key in meta}
                # The speaker is playing the reply now; music resumes after it.
                music.MUSIC.on_delivered(task_id)
                if STREAMS.deliver(task_id, meta.get("bytes", 0), error, **timing):
                    self._json(200, {"task_id": task_id, "streaming": True})
                    return
                if error:
                    TASKS.fail(task_id, "output", str(error), **meta)
                else:
                    TASKS.finish(task_id, "output", **meta)
                self._json(200, {"task_id": task_id})
                return
            if path == "/reset":
                dropped = reset_history()
                self._json(200, {"reset": True, "messages": dropped})
                return
            if path == "/process":
                task_id = _ensure_task(task_id, source="http", final_stage="process")
                text = str(data.get("input", "")).strip()
                remember_speaker(task_id, str(data.get("speaker") or "").strip() or None)
                stage = "process"
                TASKS.start(task_id, stage)
                response = respond(text, task_id=task_id)
                TASKS.check(task_id)
                TASKS.finish(task_id, stage, input=text, response=response)
                self._json(200, {"input": text, "response": response, "task_id": task_id})
                return
            if path == "/timers/stop":
                # Called on the wake word: quiet alarms and music so the
                # question can be heard.
                music.MUSIC.on_wake(str(data.get("speaker") or "").strip() or None)
                self._json(200, {"silenced": timers.TIMERS.silence()})
                return
            if path == "/announce":
                stage = "output"
                result = announce(str(data.get("text", "")), str(data.get("lang", "en")),
                                  str(data.get("speaker", "")).strip() or None, task_id)
                self._json(200, result)
                return
            if path == "/speak":
                task_id = _ensure_task(task_id, source="http")
                text = str(data.get("text", "")).strip()
                lang = str(data.get("lang", query.get("lang", ["en"])[0]))
                stage = "tts"
                TASKS.start(task_id, stage, text=text, lang=lang)
                audio = synthesize(text, lang, task_id)
                result = {"text": text, "lang": lang, **tts_urls(audio), "task_id": task_id}
                if OUTPUT_MODE == "native":
                    result["audio_ogg_path"] = str(transcode_ogg(audio, task_id))
                TASKS.finish(task_id, stage, audio_url=result["audio_url"])
                _output(task_id, result, data, query)
                self._json(200, result)
                return
            if path == "/answer":
                task_id = _ensure_task(task_id, source="http")
                text = str(data.get("text", "")).strip()
                lang = str(data.get("lang", "auto")).lower()
                speaker = str(data.get("speaker") or "").strip() or None
                remember_speaker(task_id, speaker)
                # Streamed sentences go out over Cast, which would replace music.
                if (_streams_native_reply(acknowledged=data.get("native_ack") is True)
                        and not music.MUSIC.active(speaker)):
                    stage = "process"
                    self._json(200, STREAMS.start(task_id, text, lang))
                    return
                stage = "process"
                TASKS.start(task_id, stage, text=text, lang=lang)
                reply = respond(text, task_id=task_id)
                TASKS.check(task_id)
                TASKS.finish(task_id, stage, response=reply)
                stage = "tts"
                TASKS.start(task_id, stage, text=reply, lang=lang)
                audio = synthesize(reply, lang, task_id)
                music.MUSIC.on_reply(task_id, speaker, _audio_duration(audio, task_id))
                result = {"input": text, "response": reply, "lang": lang, **tts_urls(audio), "task_id": task_id}
                if OUTPUT_MODE == "native":
                    result["audio_ogg_path"] = str(transcode_ogg(audio, task_id))
                TASKS.finish(task_id, stage, audio_url=result["audio_url"])
                _output(task_id, result, data, query)
                self._json(200, result)
                return
            if path in {"/transcribe", "/turn"}:
                if not raw:
                    raise ValueError("audio body is required")
                final_stage = "transcribe" if path == "/transcribe" else "output"
                task_id = _ensure_task(task_id, source="http", final_stage=final_stage)
                lang = str(query.get("lang", ["auto"])[0])
                stage = "transcribe"
                TASKS.start(task_id, stage, lang=lang, bytes=len(raw))
                with tempfile.NamedTemporaryFile(prefix="input-", suffix=".audio",
                                                 dir=DATA_DIR, delete=False) as temp:
                    temp.write(raw)
                    source = Path(temp.name)
                try:
                    text = transcribe_audio(source, lang, task_id)
                finally:
                    source.unlink(missing_ok=True)
                TASKS.finish(task_id, stage, text=text, lang=lang)
                if path == "/transcribe":
                    self._json(200, {"text": text, "lang": lang, "task_id": task_id})
                    return
                stage = "process"
                TASKS.start(task_id, stage, text=text)
                reply = respond(text, task_id=task_id)
                TASKS.check(task_id)
                TASKS.finish(task_id, stage, response=reply)
                result = {"input": text, "response": reply, "lang": lang, "task_id": task_id}
                if query.get("speak", ["1"])[0] not in {"0", "false", "no"}:
                    stage = "tts"
                    TASKS.start(task_id, stage, text=reply, lang=lang)
                    audio = synthesize(reply, lang, task_id)
                    result.update(tts_urls(audio))
                    if OUTPUT_MODE == "native":
                        result["audio_ogg_path"] = str(transcode_ogg(audio, task_id))
                    TASKS.finish(task_id, stage, audio_url=result["audio_url"])
                    _output(task_id, result, data, query)
                else:
                    TASKS.skip(task_id, "tts", reason="speak=false")
                    TASKS.skip(task_id, "output", reason="speak=false")
                self._json(200, result)
                return
            self._json(404, {"error": "not found"})
        except TaskCancelled as exc:
            if task_id:
                TASKS.stage(task_id, stage, "interrupted", error=str(exc))
            self._json(409, {"error": "interrupted", "task_id": task_id})
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if task_id:
                _fail(task_id, stage, exc)
            self._json(400 if isinstance(exc, ValueError) else 500,
                       {"error": f"{type(exc).__name__}: {exc}", "task_id": task_id})
        except Exception as exc:
            if task_id:
                _fail(task_id, stage, exc)
            self._json(500, {"error": f"{type(exc).__name__}: {exc}", "task_id": task_id})

    def log_message(self, fmt, *args):
        print(json.dumps({"time": self.log_date_time_string(), "client": self.client_address[0],
                          "message": fmt % args}), flush=True)


def main():
    TASKS.enable_history(DATA_DIR / "pipeline-history.sqlite3")
    skills.set_announcer(announce)
    # The conversation survives restarts unless HISTORY_FILE is "off".
    history_file = os.environ.get("HISTORY_FILE", str(DATA_DIR / "conversation.json")).strip()
    if history_file.lower() not in ("", "off", "0", "none"):
        processor.load_history(history_file)
    processor.start_idle_watch()
    timers.start(DATA_DIR / "timers.json",
                 synthesize=lambda text, task_id: synthesize(text, "en", task_id),
                 url_for=lambda path: tts_urls(path)["audio_url"])
    music.start(DATA_DIR, TTS_DIR, url_for=lambda path: tts_urls(path)["audio_url"])
    skills.load_modules()
    print(f"voice commands: {', '.join(skills.names())}", flush=True)
    if TTS_BACKEND == "silero_pocket":
        FAST_TTS.warm()
    if voice_live_enabled():
        LIVE_TURNS.warm()
    if MONITOR_ENABLED:
        tests = TestPipeline(TASKS, transcribe=transcribe_audio, respond=respond,
                             synthesize=synthesize, urls=tts_urls, player=PLAYER, data_dir=DATA_DIR)
        monitor = start_monitor(TASKS, host=MONITOR_HOST, port=MONITOR_PORT,
                                log_path=LOG_PATH, test_pipeline=tests, max_body=MAX_BODY,
                                context=SimpleNamespace(snapshot=processor.context_snapshot,
                                                        compact=processor.compact_conversation,
                                                        reset=reset_history))
        print(f"monitor listening on {MONITOR_HOST}:{monitor.server_port}", flush=True)
    server = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), Handler)
    warm_cast = voice_live_enabled() or OUTPUT_MODE == "cast" or _streams_native_reply(acknowledged=True)
    if warm_cast and PLAYER_ENABLED and PLAYER.available():
        threading.Thread(target=PLAYER.warm, name="cast-warm", daemon=True).start()
    print(f"processor listening on {LISTEN_HOST}:{LISTEN_PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
