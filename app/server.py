#!/usr/bin/env python3
"""Small HTTP service for local transcription, LLM replies, and TTS."""

import json
import atexit
import math
import re
import subprocess
import threading
import tempfile
import time
import traceback
from types import SimpleNamespace
import urllib.request
import uuid
import shutil
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import config
from .config import data_dir, env_bool, env_float, env_int, env_path, env_str
from .log import failure
from .monitor import start_monitor
from .fast_tts import FastTTS
from . import player as cast
from .player import PLAYER, player_for
from . import processor
from .processor import history_state, remember_speaker, reset_history, respond
from . import clock, commands, help_topics, music, news, skills, timers, volume, weather  # noqa: F401  (they register skills)
from . import housekeeping
from .reply_stream import ReplyStreams
from .tasks import TASKS, TaskCancelled
from .telemetry import ProcessPeak
from .test_pipeline import TestPipeline

DATA_DIR = data_dir()
TTS_DIR = env_path("TTS_DIR", DATA_DIR / "tts")
TTS_DIR.mkdir(parents=True, exist_ok=True)

STT_MODEL = env_path("STT_MODEL", "/app/models/stt/futo-base.en.bin")
WHISPER_BIN = env_path("WHISPER_BIN", "/usr/local/bin/whisper-cli")
WHISPER_GPU_BIN = env_str("WHISPER_GPU_BIN")
# Optional resident whisper.cpp server (keeps the model loaded and the GPU warm).
# When it fails, transcription falls back to the CLI binaries above.
WHISPER_SERVER_URL = env_str("WHISPER_SERVER_URL").rstrip("/")


@config.on_change
def _settings():
    """Settings that may change while running (see config.LIVE); rerun when the
    live settings file changes."""
    global WHISPER_SERVER_TIMEOUT, STT_BEAM_SIZE, STT_BEST_OF, NATIVE_BITRATE
    WHISPER_SERVER_TIMEOUT = env_float("WHISPER_SERVER_TIMEOUT", 30.0)
    # Greedy decoding by default: whisper-cli otherwise uses a 5-wide beam
    # search, five times the decoder work for little gain on short commands.
    STT_BEAM_SIZE = env_int("STT_BEAM_SIZE", 1)
    STT_BEST_OF = env_int("STT_BEST_OF", 1)
    NATIVE_BITRATE = env_str("NATIVE_BITRATE", "32k")


_settings()
PROJECT_DIR = Path(__file__).resolve().parent.parent
FAST_TTS = FastTTS(
    env_str("FAST_TTS_PYTHON", str(PROJECT_DIR / "models/fast-tts-env/bin/python")),
    env_str("FAST_TTS_DIR", str(PROJECT_DIR / "models/fast-tts")),
    threads=env_int("FAST_TTS_THREADS", 2))
atexit.register(FAST_TTS.close)
PC_IP = env_str("PC_IP", "127.0.0.1")
PUBLIC_BASE_URL = env_str("PUBLIC_BASE_URL", f"http://{PC_IP}/tts").rstrip("/")
LISTEN_HOST = env_str("LISTEN_HOST", "127.0.0.1")
LISTEN_PORT = env_int("LISTEN_PORT", 8099)
STT_THREADS = env_int("STT_THREADS", 6)
# ffmpeg defaults to ~30 threads on this CPU; the unit caps tasks, and these
# clips are tiny. One decoder/filter thread keeps each call at ~6 threads.
FFMPEG_THREADS = ("-threads", "1", "-filter_threads", "1")
MAX_BODY = env_int("MAX_BODY", 32 * 1024 * 1024)
OUTPUT_MODE = env_str("OUTPUT_MODE", "cast").lower()
NATIVE_TEMPLATE = env_path("NATIVE_TEMPLATE", DATA_DIR / "native-template.bin")
MONITOR_HOST = env_str("MONITOR_HOST", "127.0.0.1")
MONITOR_PORT = env_int("MONITOR_PORT", 53412)
MONITOR_ENABLED = env_bool("MONITOR_ENABLED", True)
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


def _is_stt_wav(path: Path) -> bool:
    """Already what whisper wants: 16 kHz mono 16-bit WAV (the S3 server sends this)."""
    try:
        with wave.open(str(path), "rb") as audio:
            return (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
    except (wave.Error, EOFError, OSError):
        return False


def _prepare_audio(source: Path, destination: Path, task_id: str | None = None):
    if _is_stt_wav(source):
        shutil.copyfile(source, destination)
        return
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


def _transcribe_server(wav: Path, audio_ctx: int, task_id: str | None) -> str | None:
    """Transcribe with the resident whisper-server; None means fall back to the CLI."""
    TASKS.check(task_id)
    body, content_type = _multipart({
        "language": "en", "audio_ctx": audio_ctx, "beam_size": STT_BEAM_SIZE,
        "best_of": STT_BEST_OF, "no_timestamps": "true", "response_format": "json",
    }, wav.name, wav.read_bytes())
    request = urllib.request.Request(f"{WHISPER_SERVER_URL}/inference", data=body,
                                     headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=WHISPER_SERVER_TIMEOUT) as response:
            payload = json.loads(response.read())
        text = payload["text"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        failure("whisper_server_failed", exc)
        return None
    TASKS.check(task_id)
    return " ".join(line.strip() for line in str(text).splitlines() if line.strip())


def transcribe_audio(source: Path, task_id: str | None = None) -> str:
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
        if WHISPER_SERVER_URL:
            text = _transcribe_server(wav, audio_ctx, task_id)
            if text is not None:
                if task_id:
                    elapsed = time.monotonic() - started
                    TASKS.start(task_id, "transcribe", metrics={
                        "local": True, "backend": "whisper-server", "audio_seconds": duration,
                        "first_chunk_seconds": elapsed, "total_seconds": elapsed,
                    })
                return text
        args = ["-m", STT_MODEL, "-l", "en", "-t", STT_THREADS, "-nt", "-np",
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


def _english(lang):
    """Requests may still name a language; the assistant only speaks English.
    "en", an English locale, "auto" or nothing pass; anything else is refused."""
    lang = str(lang or "en").strip().lower()
    if lang in {"auto", "en"} or lang.startswith("en-"):
        return "en"
    raise ValueError("Only English is supported")


# Bracketed ASCII markup an LLM may emit ([laughter], [sigh]); never spoken.
SOUND_TAG = re.compile(r"\s*\[[A-Za-z][A-Za-z0-9_-]*\]")


def _strip_sound_tags(text):
    text = SOUND_TAG.sub(" ", text)
    text = re.sub(r"\s+([,.!?;:…])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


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
        failure("pitch_shift_failed", exc, limit=300)
    finally:
        shifted.unlink(missing_ok=True)


def synthesize(text: str, task_id: str | None = None, *, pitch=True) -> Path:
    """Speak text to a WAV. pitch=False leaves a skill reply's pitch shift to the caller."""
    text = text.strip()
    if not text:
        raise ValueError("text must not be empty")
    if len(text) > 2000:
        raise ValueError("text is too long (max 2000 characters)")
    output = TTS_DIR / f"reply-{uuid.uuid4().hex}.wav"
    started = time.monotonic()
    text = _strip_sound_tags(text)
    if not text:
        raise ValueError("text must contain speech, not only sound tags")
    TASKS.check(task_id)
    if task_id:
        TASKS.start(task_id, "tts", engine=FAST_TTS.model())
    report = FAST_TTS.synthesize(text, output, check=lambda: TASKS.check(task_id),
                                 voice=skills.voice_for(task_id))
    semitones = skills.pitch_for(task_id) if pitch else 0
    if semitones:
        shift_pitch(output, semitones, task_id)
    if task_id:
        TASKS.start(task_id, "tts", engine=report["engine"], metrics=report)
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


def transcode_ogg(source: Path, task_id: str | None = None, *, semitones=0) -> Path:
    """WAV to Ogg Opus for a native reply, shifting pitch in the same pass."""
    output = source.with_suffix(".ogg")
    shift = []
    if semitones:
        with wave.open(str(source), "rb") as audio:
            shift = ["-af", pitch_filter(semitones, audio.getframerate())]
    result = _run(
        ["ffmpeg", "-v", "error", "-y", *FFMPEG_THREADS, "-i", source, *shift, "-c:a", "libopus",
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


def synthesize_lines(next_line, task_id):
    """Synthesize each incoming sentence as it arrives."""
    while (line := next_line()) is not None:
        text = _strip_sound_tags(line)
        if text:
            TASKS.check(task_id)
            yield text, synthesize(text, task_id, pitch=False)


def _wants_play(data, query):
    value = data.get("play", query.get("play", ["0"])[0])
    return str(value).lower() in {"1", "true", "yes"}


def _cast_ready():
    """Cast can play the sentences after the first one."""
    return (cast.ENABLED and PLAYER.available()
            and all((DATA_DIR / "cast" / name).is_file() for name in CAST_SDK_FILES))


def _reply_done(task_id, speaker, seconds):
    """A streamed reply ends in seconds: music on that speaker resumes after it."""
    music.MUSIC.on_reply(task_id, speaker, seconds)
    music.MUSIC.on_delivered(task_id)


def _task_id(query, data=None):
    raw = (data or {}).get("task_id") or query.get("task_id", [""])[0]
    raw = str(raw or "").strip()
    return raw[:200] or None


def announce(text, speaker=None, task_id=None):
    """Speak on a speaker unprompted, over Cast, in any OUTPUT_MODE.

    Voice turns can only answer a question; this is the only way to start
    speaking on our own, which timers and alarms need. speaker is an IP
    address or Cast name; None is the default (first of CAST_HOSTS).
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("text is required")
    if not cast.ENABLED:
        raise RuntimeError("Cast playback is disabled; set PLAYER_ENABLED=1")
    task_id = _ensure_task(task_id, source="announce", speaker=speaker or "default")
    TASKS.start(task_id, "tts", text=text)
    audio = synthesize(text, task_id)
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
    return {"text": text, "lang": "en", "speaker": speaker or "default",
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


def _shift_for(path, task_id):
    """A streamed Cast sentence of a skill reply gets the skill pitch."""
    semitones = skills.pitch_for(task_id)
    if semitones:
        shift_pitch(path, semitones, task_id)


# Streamed sentences are synthesized unshifted: the native clip is shifted in its
# Opus pass and Cast sentences by _shift_for, so a skill reply spawns one ffmpeg
# fewer before the first audio.
STREAMS = ReplyStreams(TASKS, respond=respond, synthesize=synthesize_lines,
                       transcode=lambda path, task_id: transcode_ogg(
                           path, task_id, semitones=skills.pitch_for(task_id)),
                       duration=_audio_duration, urls=tts_urls, player=PLAYER,
                       on_done=_reply_done, player_for=player_for, shift=_shift_for)


class _Request(SimpleNamespace):
    """One POST: its query, body and the task/stage that errors are reported against."""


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

    # GET routes ------------------------------------------------------------

    def do_GET(self):
        path = urlparse(self.path).path
        handler = self.GET_ROUTES.get(path)
        if handler is not None:
            handler(self)
            return
        for pattern, handler in self.GET_PATTERNS:
            match = pattern.fullmatch(path)
            if match:
                handler(self, *match.groups())
                return
        self._get_index()

    def _get_health(self):
        checks = {
            "stt_model": STT_MODEL.is_file(),
            "whisper": WHISPER_BIN.is_file(),
            "tts": FAST_TTS.available(),
            "tts_dir": TTS_DIR.is_dir(),
            # Native replies work without Cast (one clip); the switch and Cast mode need it.
            "player": not cast.ENABLED or PLAYER.available(),
            "output_mode": OUTPUT_MODE,
            "native_template": OUTPUT_MODE != "native" or NATIVE_TEMPLATE.is_file(),
        }
        # The live settings file: whether it is seen, and which names it sets
        # (names only), plus the voices a skill reply would use.
        settings = {"file": str(config.settings_file()),
                    "found": config.settings_file().is_file(),
                    "overridden": config.overridden(),
                    "voice": FAST_TTS.model(),
                    "skill_voice": skills.VOICE if skills.own_voice() else None,
                    "skill_pitch": skills.PITCH}
        self._json(200 if all(checks.values()) else 503,
                   {"ok": all(checks.values()), "checks": checks, "settings": settings})

    def _get_timers(self):
        now = timers.TIMERS.clock()
        self._json(200, {
            "timers": [{"name": timer.name, "kind": timer.kind, "seconds": timer.seconds,
                        "remaining": round(max(0.0, timer.deadline - now), 1)}
                       for timer in timers.TIMERS.active()],
            "ringing": [timer.label() for timer in timers.TIMERS.ringing()],
            "speakers": [speaker or "default" for speaker in timers.TIMERS.speakers()],
        })

    def _get_memory(self):
        self._json(200, {**history_state(), "skills": skills.names()})

    def _get_context(self):
        # What the model is sent before the next question, word for word.
        self._json(200, processor.context_snapshot())

    def _get_commands(self):
        # The in-memory command log, oldest first; ?minutes=5 or ?last=3 narrows it.
        query = self._query()
        try:
            minutes = float(query["minutes"][0]) if "minutes" in query else None
            last = int(query["last"][0]) if "last" in query else None
        except ValueError:
            self._json(400, {"error": "minutes and last must be numbers"})
            return
        self._json(200, {"commands": skills.recent_commands(
            count=last, seconds=minutes * 60 if minutes is not None else None)})

    def _get_models(self):
        self._json(200, {
            "stt": str(STT_MODEL),
            "tts": FAST_TTS.model(),
        })

    def _get_tasks(self):
        self._json(200, {"tasks": TASKS.snapshot()})

    def _get_tts(self, requested):
        name = Path(requested).name
        audio = TTS_DIR / name
        if name != requested or not audio.is_file() or audio.suffix.lower() != ".wav":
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

    def _get_index(self):
        self._json(200, {
            "service": "local-nest-mini processor",
            "endpoints": ["/health", "/models", "/memory", "/context", "/process", "/transcribe", "/turn", "/speak", "/answer", "/task/start", "/task/output", "/tasks"],
        })

    # POST routes -----------------------------------------------------------

    def do_POST(self):
        req = _Request(task_id=None, stage="request")
        try:
            req.query = self._query()
            path = urlparse(self.path).path
            req.raw = self._body()
            req.data = json.loads(req.raw or b"{}") if path not in self.RAW_BODY_ROUTES else {}
            req.task_id = _task_id(req.query, req.data)
            handler = self.POST_ROUTES.get(path)
            if handler is None:
                self._json(404, {"error": "not found"})
                return
            handler(self, req)
        except TaskCancelled as exc:
            if req.task_id:
                TASKS.stage(req.task_id, req.stage, "interrupted", error=str(exc))
            self._json(409, {"error": "interrupted", "task_id": req.task_id})
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if req.task_id:
                _fail(req.task_id, req.stage, exc)
            self._json(400 if isinstance(exc, ValueError) else 500,
                       {"error": f"{type(exc).__name__}: {exc}", "task_id": req.task_id})
        except Exception as exc:
            if req.task_id:
                _fail(req.task_id, req.stage, exc)
            self._json(500, {"error": f"{type(exc).__name__}: {exc}", "task_id": req.task_id})

    def _post_task_cancel(self, req):
        if not req.task_id:
            raise ValueError("task_id is required")
        music.MUSIC.on_delivered(req.task_id)
        # Remember cancellation even if the S3 worker is still waiting
        # for its model lock and has not sent /task/start yet.
        if not TASKS.exists(req.task_id):
            TASKS.create(req.task_id, source="nest")
        TASKS.cancel(req.task_id)
        self._json(200, {"task_id": req.task_id, "interrupted": True})

    def _post_task_start(self, req):
        meta = dict(req.data)
        meta.pop("task_id", None)
        created = meta.pop("received", None)
        req.task_id = _ensure_task(req.task_id, created=created, source="nest", **meta)
        TASKS.finish(req.task_id, "received", **meta)
        TASKS.check(req.task_id)
        self._json(200, {"task_id": req.task_id})

    def _post_task_output(self, req):
        task_id = req.task_id = _ensure_task(req.task_id, source="nest")
        meta = dict(req.data)
        meta.pop("task_id", None)
        error = meta.pop("error", None)
        timing = {key: meta[key] for key in ("endpoint_to_native_ms", "speech_to_native_ms")
                  if key in meta}
        if STREAMS.deliver(task_id, meta.get("bytes", 0), error, **timing):
            # Music resumes when the stream's last sentence has played.
            self._json(200, {"task_id": task_id, "streaming": True})
            return
        # The speaker is playing the reply now; music resumes after it.
        music.MUSIC.on_delivered(task_id)
        if error:
            TASKS.fail(task_id, "output", str(error), **meta)
        else:
            TASKS.finish(task_id, "output", **meta)
        self._json(200, {"task_id": task_id})

    def _post_reset(self, req):
        dropped = reset_history()
        self._json(200, {"reset": True, "messages": dropped})

    def _post_process(self, req):
        task_id = req.task_id = _ensure_task(req.task_id, source="http", final_stage="process")
        text = str(req.data.get("input", "")).strip()
        remember_speaker(task_id, str(req.data.get("speaker") or "").strip() or None)
        req.stage = "process"
        TASKS.start(task_id, req.stage)
        response = respond(text, task_id=task_id)
        TASKS.check(task_id)
        TASKS.finish(task_id, req.stage, input=text, response=response)
        self._json(200, {"input": text, "response": response, "task_id": task_id})

    def _post_timers_stop(self, req):
        # Called on the wake word: quiet alarms and music so the
        # question can be heard.
        music.MUSIC.on_wake(str(req.data.get("speaker") or "").strip() or None)
        self._json(200, {"silenced": timers.TIMERS.silence()})

    def _post_announce(self, req):
        req.stage = "output"
        _english(str(req.data.get("lang", "en")))
        result = announce(str(req.data.get("text", "")),
                          str(req.data.get("speaker", "")).strip() or None, req.task_id)
        self._json(200, result)

    def _post_speak(self, req):
        data, query = req.data, req.query
        task_id = req.task_id = _ensure_task(req.task_id, source="http")
        text = str(data.get("text", "")).strip()
        _english(data.get("lang", query.get("lang", ["en"])[0]))
        req.stage = "tts"
        TASKS.start(task_id, req.stage, text=text)
        audio = synthesize(text, task_id)
        result = {"text": text, "lang": "en", **tts_urls(audio), "task_id": task_id}
        if OUTPUT_MODE == "native":
            result["audio_ogg_path"] = str(transcode_ogg(audio, task_id))
        TASKS.finish(task_id, req.stage, audio_url=result["audio_url"])
        _output(task_id, result, data, query)
        self._json(200, result)

    def _post_answer(self, req):
        data, query = req.data, req.query
        task_id = req.task_id = _ensure_task(req.task_id, source="http")
        text = str(data.get("text", "")).strip()
        _english(data.get("lang"))
        speaker = str(data.get("speaker") or "").strip() or None
        remember_speaker(task_id, speaker)
        # Speaker turns stream: the first sentence is the native reply and
        # later ones play over Cast (music is held until the reply ends).
        # native_ack comes only from nest-s3, which always needs the native
        # clip, so this does not depend on OUTPUT_MODE.
        if data.get("native_ack") is True:
            req.stage = "process"
            self._json(200, STREAMS.start(task_id, text, speaker=speaker, cast=_cast_ready()))
            return
        req.stage = "process"
        TASKS.start(task_id, req.stage, text=text)
        reply = respond(text, task_id=task_id)
        TASKS.check(task_id)
        TASKS.finish(task_id, req.stage, response=reply)
        req.stage = "tts"
        TASKS.start(task_id, req.stage, text=reply)
        audio = synthesize(reply, task_id)
        music.MUSIC.on_reply(task_id, speaker, _audio_duration(audio, task_id))
        result = {"input": text, "response": reply, "lang": "en", **tts_urls(audio), "task_id": task_id}
        if OUTPUT_MODE == "native":
            result["audio_ogg_path"] = str(transcode_ogg(audio, task_id))
        TASKS.finish(task_id, req.stage, audio_url=result["audio_url"])
        _output(task_id, result, data, query)
        self._json(200, result)

    def _transcribed(self, req, final_stage):
        """Transcribe the request's audio body: the start of /transcribe and /turn."""
        if not req.raw:
            raise ValueError("audio body is required")
        task_id = req.task_id = _ensure_task(req.task_id, source="http", final_stage=final_stage)
        _english(req.query.get("lang", ["en"])[0])
        req.stage = "transcribe"
        TASKS.start(task_id, req.stage, bytes=len(req.raw))
        with tempfile.NamedTemporaryFile(prefix="input-", suffix=".audio",
                                         dir=DATA_DIR, delete=False) as temp:
            temp.write(req.raw)
            source = Path(temp.name)
        try:
            text = transcribe_audio(source, task_id)
        finally:
            source.unlink(missing_ok=True)
        TASKS.finish(task_id, req.stage, text=text)
        return text

    def _post_transcribe(self, req):
        text = self._transcribed(req, "transcribe")
        self._json(200, {"text": text, "lang": "en", "task_id": req.task_id})

    def _post_turn(self, req):
        text = self._transcribed(req, "output")
        data, query, task_id = req.data, req.query, req.task_id
        req.stage = "process"
        TASKS.start(task_id, req.stage, text=text)
        reply = respond(text, task_id=task_id)
        TASKS.check(task_id)
        TASKS.finish(task_id, req.stage, response=reply)
        result = {"input": text, "response": reply, "lang": "en", "task_id": task_id}
        if query.get("speak", ["1"])[0] not in {"0", "false", "no"}:
            req.stage = "tts"
            TASKS.start(task_id, req.stage, text=reply)
            audio = synthesize(reply, task_id)
            result.update(tts_urls(audio))
            if OUTPUT_MODE == "native":
                result["audio_ogg_path"] = str(transcode_ogg(audio, task_id))
            TASKS.finish(task_id, req.stage, audio_url=result["audio_url"])
            _output(task_id, result, data, query)
        else:
            TASKS.skip(task_id, "tts", reason="speak=false")
            TASKS.skip(task_id, "output", reason="speak=false")
        self._json(200, result)

    GET_ROUTES = {
        "/health": _get_health,
        "/timers": _get_timers,
        "/memory": _get_memory,
        "/context": _get_context,
        "/commands": _get_commands,
        "/models": _get_models,
        "/tasks": _get_tasks,
    }
    # (pattern, handler): the groups are passed to the handler. Anything else gets the index.
    GET_PATTERNS = [(re.compile(r"/tts/(.*)", re.DOTALL), _get_tts)]
    POST_ROUTES = {
        "/task/cancel": _post_task_cancel,
        "/task/start": _post_task_start,
        "/task/output": _post_task_output,
        "/reset": _post_reset,
        "/process": _post_process,
        "/timers/stop": _post_timers_stop,
        "/announce": _post_announce,
        "/speak": _post_speak,
        "/answer": _post_answer,
        "/transcribe": _post_transcribe,
        "/turn": _post_turn,
    }
    # Their body is audio, not JSON.
    RAW_BODY_ROUTES = {"/transcribe", "/turn"}

    def log_message(self, fmt, *args):
        print(json.dumps({"time": self.log_date_time_string(), "client": self.client_address[0],
                          "message": fmt % args}), flush=True)


def main():
    TASKS.enable_history(DATA_DIR / "pipeline-history.sqlite3")
    housekeeping.start(DATA_DIR, TTS_DIR, TASKS.history)
    config.watch()
    skills.set_announcer(announce)
    # The conversation survives restarts unless HISTORY_FILE is "off".
    history_file = env_str("HISTORY_FILE", str(DATA_DIR / "conversation.json"))
    if history_file.lower() not in ("", "off", "0", "none"):
        processor.load_history(history_file)
    processor.start_idle_watch()
    timers.start(DATA_DIR / "timers.json",
                 synthesize=synthesize,
                 url_for=lambda path: tts_urls(path)["audio_url"])
    music.start(DATA_DIR, TTS_DIR, url_for=lambda path: tts_urls(path)["audio_url"])
    skills.load_modules()
    print(f"voice commands: {', '.join(skills.names())}", flush=True)
    FAST_TTS.warm()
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
    if cast.ENABLED and PLAYER.available():
        threading.Thread(target=PLAYER.warm, name="cast-warm", daemon=True).start()
    print(f"processor listening on {LISTEN_HOST}:{LISTEN_PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
