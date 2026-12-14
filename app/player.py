"""Play generated WAV files on Cast devices.

The default speaker is the first of CAST_HOSTS, connected to directly by IP,
or else the mDNS device named CAST_NAME. player_for() returns a player for any
other speaker, by IP address or by name, each with its own connection.
"""

import ipaddress
import json
import os
import threading
import time
import urllib.request
import uuid

from .tasks import TASKS, TaskCancelled

CAST_NAME = os.environ.get("CAST_NAME", "Office speaker")
ENABLED = os.environ.get("PLAYER_ENABLED", "0").lower() in {"1", "true", "yes"}
TIMEOUT = float(os.environ.get("CAST_TIMEOUT", "10"))
DISCOVERY_TIMEOUT = float(os.environ.get("CAST_DISCOVERY_TIMEOUT", "3"))
CONNECT_TIMEOUT = float(os.environ.get("CAST_CONNECT_TIMEOUT", "3"))
# Speakers reached by IP: no mDNS needed, which matters on networks where
# multicast does not cross into containers or between Wi-Fi bands.
CAST_HOSTS = [host.strip() for host in os.environ.get("CAST_HOSTS", "").split(",") if host.strip()]
CAST_PORT = 8009


def _describe(host):
    """(uuid, model, name) from the speaker's own setup API, with a fallback."""
    try:
        with urllib.request.urlopen(f"http://{host}:8008/setup/eureka_info",
                                    timeout=CONNECT_TIMEOUT) as reply:
            info = json.load(reply)
        return uuid.UUID(info["ssdp_udn"]), None, info.get("name") or host
    except (OSError, ValueError, KeyError, TypeError):
        return uuid.uuid5(uuid.NAMESPACE_DNS, host), None, host


def _is_address(value):
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


class _Player:
    def __init__(self, host=None, name=None):
        self._lock = threading.Lock()
        self._cast = None
        self._browser = None
        self.host = host
        self.name = name

    def available(self):
        try:
            import pychromecast  # noqa: F401
        except ImportError:
            return False
        return True

    def _connect(self):
        if self._cast is not None:
            return self._cast
        import pychromecast

        if self.host:
            cast = pychromecast.get_chromecast_from_host(
                (self.host, CAST_PORT, *_describe(self.host)), tries=1, timeout=CONNECT_TIMEOUT)
            cast.wait(timeout=CONNECT_TIMEOUT)
            self._cast = cast
            return cast
        name = self.name or CAST_NAME
        casts, browser = pychromecast.get_chromecasts(timeout=DISCOVERY_TIMEOUT)
        cast = next((item for item in casts if item.name == name), None)
        if cast is None:
            pychromecast.discovery.stop_discovery(browser)
            raise RuntimeError(f"Cast device not found: {name}")
        cast.wait(timeout=CONNECT_TIMEOUT)
        self._cast = cast
        self._browser = browser
        return cast

    def warm(self):
        if not ENABLED:
            return
        try:
            with self._lock:
                self._connect()
        except Exception:
            pass

    def play(self, url: str, task_id: str | None = None, *, wait=False, duration=None, live=False,
             stop_on_pause=False):
        if not ENABLED:
            return {"played": False, "reason": "player disabled"}
        with self._lock:
            TASKS.check(task_id)
            try:
                result = self._play_locked(url, task_id, live=live)
            except TaskCancelled:
                self.close()
                raise
            except Exception:
                self.close()
                TASKS.check(task_id)
                result = self._play_locked(url, task_id, live=live)
            if wait and result.get("played"):
                try:
                    self._wait_finished(url, task_id, duration, stop_on_pause=stop_on_pause)
                except TaskCancelled:
                    self._stop_media(self._cast.media_controller)
                    raise
            return result

    def _wait_finished(self, url, task_id, duration, *, stop_on_pause=False):
        media = self._cast.media_controller
        deadline = time.monotonic() + max(TIMEOUT, (duration or 0) + TIMEOUT)
        while time.monotonic() < deadline:
            TASKS.check(task_id)
            media.update_status()
            if media.status.content_id and media.status.content_id != url:
                raise RuntimeError("Cast playback was replaced")
            # Someone paused it on the device (for example "Hey Google, stop"
            # handled by the speaker itself). For an alarm that means stop.
            if stop_on_pause and media.status.player_state == "PAUSED":
                self._stop_media(media)
                return
            if media.status.player_state == "IDLE":
                reason = media.status.idle_reason
                if reason in {None, "FINISHED"}:
                    return
                raise RuntimeError(f"Cast playback ended: {reason}")
            time.sleep(.1)
        self._stop_media(media)
        raise RuntimeError("Cast playback did not finish in time")

    @staticmethod
    def _stop_media(media):
        try:
            media.stop(timeout=1)
        except Exception:
            pass

    def _play_locked(self, url: str, task_id: str | None = None, *, live=False):
        cast = self._connect()
        media = cast.media_controller
        if live:
            media.play_media(url, "audio/mpeg", stream_type="LIVE")
        else:
            media.play_media(url, "audio/wav")
        state = "UNKNOWN"
        for _ in range(int(TIMEOUT / 0.25)):
            time.sleep(0.25)
            if TASKS.cancelled(task_id):
                self._stop_media(media)
                raise TaskCancelled("task interrupted")
            state = media.status.player_state
            if state in {"PLAYING", "BUFFERING"} and media.status.content_id == url:
                break
            if (state == "IDLE" and media.status.content_id == url
                    and media.status.idle_reason == "FINISHED"):
                break
        content_id = media.status.content_id or ""
        if state in {"PLAYING", "BUFFERING"} and content_id == url:
            return {"played": True, "state": state, "url": url}
        if state == "IDLE" and content_id == url:
            return {"played": True, "state": state, "url": url}
        raise RuntimeError(f"Cast did not start playback: {state}")

    def _with_cast(self, action):
        """Run action(cast) on a live connection, reconnecting once if stale."""
        if not ENABLED:
            raise RuntimeError("Cast control is disabled; set PLAYER_ENABLED=1")
        with self._lock:
            try:
                return action(self._connect())
            except Exception:
                self.close()
                return action(self._connect())

    def volume(self):
        """(level 0..1, muted) as the speaker reports it."""
        return self._with_cast(lambda cast: (cast.status.volume_level, cast.status.volume_muted))

    def set_volume(self, level):
        """Set the speaker's own volume, which also governs its spoken replies."""
        level = min(1.0, max(0.0, float(level)))
        def apply(cast):
            if cast.status.volume_muted:
                cast.set_volume_muted(False)
            cast.set_volume(level)
            return level
        return self._with_cast(apply)

    def set_muted(self, muted):
        return self._with_cast(lambda cast: cast.set_volume_muted(bool(muted)))

    # Music: non-blocking media control, so a long-running session can load a
    # track, watch it and pause or resume it while sharing the speaker.
    def media_load(self, url, content_type, *, position=0.0, title=None, artist=None):
        metadata = {"metadataType": 3, "title": title or "", "artist": artist or ""}
        def load(cast):
            cast.media_controller.play_media(
                url, content_type, title=title, current_time=position or None,
                stream_type="BUFFERED", metadata=metadata)
        return self._with_cast(load)

    def media_status(self):
        """What the speaker's media player reports: content, state and position."""
        def read(cast):
            media = cast.media_controller
            status = media.status
            now = time.monotonic()
            if now - getattr(self, "_status_asked", 0) > 2:
                self._status_asked = now
                try:
                    media.update_status()
                except Exception:
                    pass
            return {"content_id": status.content_id, "state": status.player_state,
                    "idle_reason": status.idle_reason,
                    "position": status.adjusted_current_time or status.current_time or 0.0}
        return self._with_cast(read)

    def media_pause(self):
        return self._with_cast(lambda cast: cast.media_controller.pause())

    def media_play(self):
        return self._with_cast(lambda cast: cast.media_controller.play())

    def media_stop(self):
        return self._with_cast(lambda cast: self._stop_media(cast.media_controller))

    def stop(self, url):
        with self._lock:
            if self._cast is not None:
                media = self._cast.media_controller
                if media.status.content_id == url:
                    self._stop_media(media)

    def close(self):
        if self._cast is not None:
            try:
                self._cast.disconnect(timeout=1)
            except Exception:
                pass
            self._cast = None
        if self._browser is not None:
            try:
                import pychromecast

                pychromecast.discovery.stop_discovery(self._browser)
            finally:
                self._browser = None
                self._cast = None


PLAYER = _Player(host=CAST_HOSTS[0]) if CAST_HOSTS else _Player()
_PLAYERS = {CAST_HOSTS[0]: PLAYER} if CAST_HOSTS else {}
_PLAYERS_LOCK = threading.Lock()


def player_for(speaker=None):
    """The player for a speaker given by IP address or Cast name; None is the default."""
    if not speaker or not str(speaker).strip():
        return PLAYER
    key = str(speaker).strip()
    with _PLAYERS_LOCK:
        found = _PLAYERS.get(key)
        if found is None:
            found = _Player(host=key) if _is_address(key) else _Player(name=key)
            _PLAYERS[key] = found
        return found
