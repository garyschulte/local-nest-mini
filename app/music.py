"""Music on the speakers, controlled by voice: Pandora radio, and your own
music from a DLNA server on the LAN (app.library).

The assistant is the Pandora client: it signs in with PANDORA_USER and
PANDORA_PASSWORD, downloads each track and casts it to the speaker that asked,
through the same Cast player that rings alarms. Voice commands, all local:

    play pandora / play some music           (the last station, else shuffle)
    play jazz radio / switch to jazz         (one of your stations, by name)
    play archspire / play music by queen     (a new station from an artist,
    play bohemian rhapsody by queen           song or genre, if none matches)
    create a station for archspire
    add megadeth to this station
    delete this station / delete the jazz station
    shuffle my stations
    next / skip this song
    pause / resume
    stop the music / stop                    ("stop" alone when no alarm rings)
    what's playing / what song is this
    thumbs up / I like this song
    thumbs down / I don't like this song     (also skips it)
    what stations do I have

Your own music (DLNA_URL set; see app.library):

    play I will survive by Cake / play the album Fashion Nugget / play some Cake
    shuffle my music / play my library
    refresh my music library / how many songs do I have

Without a suffix, "play ..." tries your library first, then Pandora. End it
with "from my library" or "on Pandora" to ask for just one of them.

Sharing the speaker: the wake word pauses the music so the question can be
heard, and it resumes once the reply has been spoken. An alarm or announcement
takes the speaker over; the music resumes where it left off when it ends.
Pausing on the speaker itself (its touch control) is respected.

This uses Pandora's unofficial partner API, the one the open-source clients
pianobar and pydora use, with the Android partner keys published for them. It
is not a public API: it is against Pandora's terms of use and can stop working
when Pandora changes it.
"""

from collections import deque
import difflib
import functools
import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid

from . import config
from .config import env_float, env_str
from . import player, skills, speech
from .log import event, failure
from .library import LIBRARY

USER = env_str("PANDORA_USER")
PASSWORD = env_str("PANDORA_PASSWORD")
# Published partner credentials (https://6xq.net/pandora-apidoc/json/partners/).
PARTNER = {
    "PARTNER_USER": env_str("PANDORA_PARTNER_USER", "android"),
    "PARTNER_PASSWORD": env_str("PANDORA_PARTNER_PASSWORD", "AC7IBG09A3DTSYM4R41UJWL07VLN8JI7"),
    "DEVICE": env_str("PANDORA_DEVICE", "android-generic"),
    "DECRYPTION_KEY": env_str("PANDORA_DECRYPTION_KEY", "R=U!LH$O2B#"),
    "ENCRYPTION_KEY": env_str("PANDORA_ENCRYPTION_KEY", "6#26FRL$ZWD"),
    "API_HOST": env_str("PANDORA_API_HOST", "tuner.pandora.com/services/json/"),
}


@config.on_change
def _settings():
    """PANDORA_AUDIO, PANDORA_TIMEOUT and MUSIC_*; rerun when the live settings
    file changes. The Pandora login stays in .env."""
    global AUDIO, NETWORK_TIMEOUT, RESUME_GUARD, HOLD_SECONDS
    # "mp3" asks for Pandora's 128 kbit/s MP3, which needs a paid subscription.
    AUDIO = env_str("PANDORA_AUDIO", "default").lower()
    NETWORK_TIMEOUT = env_float("PANDORA_TIMEOUT", 15.0)
    # After a reply has been spoken, wait this long before the music comes back.
    RESUME_GUARD = env_float("MUSIC_RESUME_GUARD", 0.7)
    # A wake word with no reply (or a lost one) holds the music at most this long.
    HOLD_SECONDS = env_float("MUSIC_HOLD_SECONDS", 60.0)


_settings()
STATION_CACHE_SECONDS = 600
# Tracks to queue ahead: Pandora returns a few per request.
QUEUE_LOW = 1
MAX_FAILURES = 3
CONTENT_TYPES = {".m4a": "audio/mp4", ".mp3": "audio/mpeg"}


def has_account():
    """Whether a Pandora account is named (PANDORA_USER)."""
    return bool(USER)


def configured():
    return bool(USER and PASSWORD) and player.ENABLED


# --- Tracks -------------------------------------------------------------------

class Track:
    """One song or ad from a playlist, downloaded to a file the speaker can fetch."""

    def __init__(self, item, station_name, *, fetch):
        self.item = item
        self.station_name = station_name
        self.is_ad = bool(getattr(item, "is_ad", False))
        self.title = getattr(item, "song_name", None) or getattr(item, "title", None) or ""
        self.artist = getattr(item, "artist_name", None) or getattr(item, "company_name", None) or ""
        self.path = None
        self.url = None
        self.content_type = None
        self.transcoded = False
        self._fetch = fetch
        self._lock = threading.Lock()

    def describe(self):
        if self.is_ad:
            return "an advertisement"
        if self.title and self.artist:
            return f"{self.title} by {self.artist}"
        return self.title or "an untitled track"

    def prepare(self, *, mp3=False):
        """Download (once) and make it castable. Returns False if it can't be."""
        with self._lock:
            if self.path is not None and (not mp3 or self.transcoded):
                return True
            self.discard_locked()
            try:
                self.path, self.url, self.content_type = self._fetch(self, mp3=mp3)
                self.transcoded = mp3
                if self.is_ad:
                    self.item.prepare_playback()  # Registers the ad with Pandora.
                return True
            except Exception as exc:
                failure("music_track_failed", exc, limit=300, track=self.describe())
                self.discard_locked()
                return False

    def discard(self):
        with self._lock:
            self.discard_locked()

    def discard_locked(self):
        if self.path is not None:
            Path(self.path).unlink(missing_ok=True)
        self.path = self.url = self.content_type = None


def _ffmpeg(arguments, timeout=120):
    result = subprocess.run(["ffmpeg", "-v", "error", "-y", *arguments],
                            capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip()[-300:] or "ffmpeg failed")


def _codec(path):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                             "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path)],
                            capture_output=True, timeout=30, check=False)
    return result.stdout.decode(errors="replace").strip().lower()


def download(url, directory, *, mp3=False, timeout=None):
    """Fetch a track and store it as .m4a (AAC, copied) or .mp3. Returns the path."""
    directory = Path(directory)
    stem = f"music-{uuid.uuid4().hex}"
    raw = directory / f"{stem}.download"
    try:
        with urllib.request.urlopen(url, timeout=timeout or NETWORK_TIMEOUT) as reply, raw.open("wb") as out:
            shutil.copyfileobj(reply, out)
        codec = _codec(raw)
        if codec == "mp3" and not mp3:
            output = directory / f"{stem}.mp3"
            raw.replace(output)
        elif codec == "aac" and not mp3:
            output = directory / f"{stem}.m4a"
            _ffmpeg(["-i", str(raw), "-vn", "-c:a", "copy", "-movflags", "+faststart",
                     "-f", "mp4", str(output)])
        else:
            output = directory / f"{stem}.mp3"
            _ffmpeg(["-i", str(raw), "-vn", "-c:a", "libmp3lame", "-b:a", "160k", str(output)])
        output.chmod(0o644)
        return output
    finally:
        raw.unlink(missing_ok=True)


# --- Pandora ----------------------------------------------------------------

class Pandora:
    """The account: sign-in, stations, playlists and feedback, one call at a time."""

    def __init__(self, factory=None):
        self._factory = factory or self._build
        self._client = None
        self._lock = threading.Lock()
        self._stations = None
        self._stations_at = 0.0

    @staticmethod
    def _build():
        from pandora.clientbuilder import SettingsDictBuilder
        client = SettingsDictBuilder(dict(PARTNER)).build()
        # pydora sets no timeout; a stalled request must not hang a voice turn.
        session = client.transport._http
        session.request = functools.partial(session.request, timeout=NETWORK_TIMEOUT)
        client.login(USER, PASSWORD)
        return client

    def _call(self, action):
        with self._lock:
            if self._client is None:
                self._client = self._factory()
                event("pandora_signed_in")
            return action(self._client)

    def stations(self, *, fresh=False):
        now = time.monotonic()
        if fresh or self._stations is None or now - self._stations_at > STATION_CACHE_SECONDS:
            self._stations = list(self._call(lambda client: client.get_station_list()))
            self._stations_at = now
        return self._stations

    def playlist(self, station):
        if AUDIO == "mp3":
            from pandora.models.playlist import AdditionalAudioUrl
            extra = [AdditionalAudioUrl.HTTP_128_MP3]
        else:
            extra = None
        return list(self._call(lambda client: client.get_playlist(station.token, extra)))

    def search(self, text):
        return self._call(lambda client: client.search(
            text, include_near_matches=True, include_genre_stations=True))

    def create_station(self, item):
        station = self._call(lambda _client: item.create_station())
        self._stations = None
        return station

    def add_seed(self, item, station):
        return self._call(lambda client: client.add_music(item.token, station.token))

    def delete_station(self, station):
        self._call(lambda client: client.delete_station(station.token))
        self._stations = None

    def feedback(self, track, positive):
        return self._call(lambda _client: track.item.thumbs_up() if positive
                          else track.item.thumbs_down())


def _clean_name(text):
    name = skills.normalize(text or "")
    name = re.sub(r"^(?:the|my) ", "", name)
    return re.sub(r" (?:radio|station|channel)$", "", name).strip()


def match_station(spoken, stations):
    """The station a spoken name means, or None when nothing is close."""
    want = _clean_name(re.sub(r"^(?:some|a little|a bit of|more) ", "", skills.normalize(spoken or "")))
    want = re.sub(r" (?:music|songs)$", "", want)
    if not want:
        return None
    best, best_score = None, 0.0
    for station in stations:
        if getattr(station, "is_quickmix", False):
            continue
        name = _clean_name(station.name)
        if not name:
            continue
        if want == name:
            return station
        score = difflib.SequenceMatcher(None, want, name).ratio()
        # What was said, as whole words of the name ("miles davis" in "miles
        # davis radio"). Not the reverse: "smooth jazz" is not "jazz".
        if len(want) >= 3 and re.search(rf"\b{re.escape(want)}\b", name):
            score = max(score, 0.85)
        if score > best_score:
            best, best_score = station, score
    return best if best_score >= 0.75 else None


def _plain(text):
    return re.sub(r"^(?:the|a|an) ", "", skills.normalize(text or ""))


def _similar(a, b):
    """How alike two names are, also ignoring spaces: "arch spire" is "Archspire"."""
    a, b = _plain(a), _plain(b)
    if not a or not b:
        return 0.0
    squash = lambda text: re.sub(r"[^a-z0-9]", "", text)
    return max(difflib.SequenceMatcher(None, a, b).ratio(),
               difflib.SequenceMatcher(None, squash(a), squash(b)).ratio())


# "the band archspire", "the song bohemian rhapsody": the name is what to find.
_FILLER = (r"^(?:the |a |an )?(?:band|group|artist|singer|rapper|musician|composer"
           r"|song|track|tune|genre|style|music of|songs of) ")


def describe_music(item):
    if getattr(item, "song_name", None):
        return f"{item.song_name} by {item.artist}"
    return getattr(item, "artist", None) or getattr(item, "station_name", None) or "that"


def find_music(spoken, search):
    """The artist, song or genre a spoken request means, from Pandora's search,
    or None when nothing found is close to what was said."""
    spoken = re.sub(_FILLER, "", skills.normalize(spoken))
    title, by, artist = spoken.rpartition(" by ")
    artist = re.sub(_FILLER, "", artist)  # "i will survive by the band cake"
    result = search(f"{title} {artist}" if by else spoken)
    candidates = []  # (likeness, preference, Pandora's score, item)
    if by:
        for song in result.songs or ():
            likeness = (_similar(title, song.song_name) + _similar(artist, song.artist)) / 2
            candidates.append((likeness, 2, song.score or 0, song))
        for found in result.artists or ():  # "play music by queen"
            if not title or title in {"music", "songs", "some music", "some songs"}:
                candidates.append((_similar(artist, found.artist), 3, found.score or 0, found))
    else:
        for found in result.artists or ():
            likeness = _similar(spoken, found.artist)
            if getattr(found, "likely_match", False):
                likeness = max(likeness, 0.8)
            candidates.append((likeness, 3, found.score or 0, found))
        for genre in result.genre_stations or ():
            name = re.sub(r" (?:radio|station)$", "", _plain(genre.station_name))
            candidates.append((_similar(spoken, name), 2, genre.score or 0, genre))
        for song in result.songs or ():
            candidates.append((_similar(spoken, song.song_name), 1, song.score or 0, song))
    if not candidates:
        return None
    best = max(candidates, key=lambda entry: entry[:3])
    return best[3] if best[0] >= 0.75 else None


def spoken_station(station):
    return "a shuffle of your stations" if getattr(station, "is_quickmix", False) else station.name


def _where(station):
    return getattr(station, "where", None) or f"on {spoken_station(station)}"


class _SongItem:
    """A library song, shaped like a Pandora playlist item."""
    is_ad = False

    def __init__(self, song):
        self.song_name, self.artist_name, self.audio_url = song.title, song.artist, song.url

    def prepare_playback(self):
        return self


class LibrarySource:
    """Songs from your library, played in order like a station that ends."""
    token = None
    is_quickmix = False
    is_library = True

    def __init__(self, name, songs, *, spoken=None):
        self.name = name
        self.spoken = spoken or name
        self.where = "from your library"
        self._songs = list(songs)
        self._lock = threading.Lock()

    def take(self):
        with self._lock:
            songs, self._songs = self._songs, []
        return songs


# --- Playback on one speaker --------------------------------------------------

class Session:
    """Music on one speaker. Commands set what should happen; a worker thread
    makes the speaker do it, one step at a time (step() is what tests drive)."""

    def __init__(self, service, speaker, cast, station):
        self.service = service
        self.speaker = speaker
        self.cast = cast
        self.station = station
        self.lock = threading.Lock()
        self.wakeup = threading.Event()
        self.desired = "playing"         # playing | paused | stopped
        self.actions = deque()           # ("next",) or ("station", station)
        self.queue = deque()
        self.current = None
        self.position = 0.0
        self.loaded = False              # our track is the speaker's media
        self.commanded = None            # (what we last told the speaker, when)
        self.loading_at = None           # when we last loaded a track on the speaker
        self.paused_on_speaker_at = None
        self.hold_since = None           # a voice turn holds the music
        self.release_at = None
        self.failures = 0
        self.thread = None

    # Commands, from voice turns: quick, no network or Cast traffic.
    def _set(self, **changes):
        with self.lock:
            for key, value in changes.items():
                setattr(self, key, value)
        self.wakeup.set()

    def play_station(self, station):
        with self.lock:
            self.actions.append(("station", station))
            self.desired = "playing"
        self.wakeup.set()

    def next(self):
        with self.lock:
            self.actions.append(("next",))
            if self.desired == "paused":
                self.desired = "playing"
        self.wakeup.set()

    def pause(self):
        self._set(desired="paused")

    def resume(self):
        self._set(desired="playing")

    def stop(self):
        self._set(desired="stopped")

    def hold(self, now):
        with self.lock:
            self.hold_since, self.release_at = now, None
            # The speaker may pause on its own wake word a moment before we
            # hear about the turn; that pause was not the user's.
            if (self.desired == "paused" and self.paused_on_speaker_at is not None
                    and now - self.paused_on_speaker_at < 5):
                self.desired = "playing"
        self.wakeup.set()

    def release(self, at):
        with self.lock:
            if self.hold_since is not None:
                self.release_at = at if self.release_at is None else min(self.release_at, at)
        self.wakeup.set()

    def held(self, now):
        with self.lock:
            if self.hold_since is None:
                return False
            if now - self.hold_since > HOLD_SECONDS or (self.release_at is not None
                                                         and now >= self.release_at):
                self.hold_since = self.release_at = None
                return False
            return True

    def describe(self):
        with self.lock:
            current, desired = self.current, self.desired
        if current is None:
            return f"Starting {spoken_station(self.station)}."
        prefix = "Paused: " if desired == "paused" else "This is "
        if current.is_ad:
            return f"{prefix}an advertisement."
        return f"{prefix}{current.describe()}, {_where(self.station)}."

    # The worker.
    def start(self):
        self.thread = threading.Thread(target=self._run, name="music", daemon=True)
        self.thread.start()

    def _run(self):
        errors = 0
        try:
            while True:
                try:
                    if not self.step(time.monotonic()):
                        return
                    errors = 0
                except Exception as exc:
                    errors += 1
                    failure("music_error", exc, limit=300, speaker=self.speaker or "default")
                    if errors >= 10:
                        return
                    time.sleep(1)
                self.wakeup.wait(.25)
                self.wakeup.clear()
        finally:
            if self.failures >= MAX_FAILURES:
                event("music_gave_up", speaker=self.speaker or "default", station=self.station.name)
            self._halt()
            self.service.ended(self)

    def step(self, now):
        """One look at the speaker and one action. False when the session is over."""
        with self.lock:
            desired = self.desired
            action = self.actions.popleft() if self.actions else None
        if desired == "stopped" or self.failures >= MAX_FAILURES:
            return False
        if action is not None:
            if action[0] == "station":
                self.station = action[1]
                self._clear_queue()
            self._advance(stop_media=True)
            return True
        if self.current is None:
            self._advance()
            return True
        sound = desired == "playing" and not self.held(now)
        status = self.cast.media_status() or {}
        if status.get("content_id") != self.current.url:
            if self.loading_at is not None and now - self.loading_at < 8:
                return True  # Just loaded; the speaker hasn't reported it yet.
            busy = status.get("content_id") and status.get("state") in {"PLAYING", "BUFFERING", "PAUSED"}
            if busy and self.loaded:
                event("music_interrupted", speaker=self.speaker or "default")
            self.loaded = False
            if sound and not busy:
                self.cast.media_load(self.current.url, self.current.content_type,
                                     position=self.position, title=self.current.title,
                                     artist=self.current.artist)
                self.loaded = True
                self.loading_at = now
                self.commanded = ("play", now)
            return True
        self.loaded = True
        self.loading_at = None
        state = status.get("state")
        position = status.get("position") or 0.0
        told = self.commanded[0] if self.commanded else None
        settled = self.commanded is None or now - self.commanded[1] >= 3
        if state in {"PLAYING", "BUFFERING"}:
            if position:
                self.position = position
            if not sound:
                if told != "pause":
                    self.cast.media_pause()
                    self.commanded = ("pause", now)
                elif settled and desired == "paused":
                    self._set(desired="playing")  # Played from the speaker itself.
                elif settled:
                    self.commanded = None  # Our pause was lost; send it again.
        elif state == "PAUSED":
            if position:
                self.position = position
            if sound:
                if told != "play":
                    self.cast.media_play()
                    self.commanded = ("play", now)
                elif settled:
                    with self.lock:  # Paused on the speaker itself.
                        self.desired = "paused"
                        self.paused_on_speaker_at = now
                    self.commanded = ("pause", now)  # It is paused; resuming means play.
                    event("music_paused_on_speaker", speaker=self.speaker or "default")
        elif state == "IDLE":
            reason = status.get("idle_reason")
            if reason == "ERROR":
                event("music_playback_error", track=self.current.describe())
                if not self.current.transcoded and self.current.prepare(mp3=True):
                    self.loaded = False  # Retry it once as MP3.
                    return True
                self.failures += 1
                self._advance()
            elif reason == "FINISHED" or reason is None and self.position > 0:
                self.failures = 0
                self._advance()
            else:  # Cancelled or interrupted by another sender: load it again.
                self.loaded = False
        return True

    def _clear_queue(self):
        with self.lock:
            queued, self.queue = list(self.queue), deque()
        for track in queued:
            track.discard()

    def _advance(self, *, stop_media=False):
        if stop_media and self.loaded:
            self.cast.media_stop()
        old, self.current = self.current, None
        self.loaded = False
        self.loading_at = None
        self.position = 0.0
        self.commanded = None
        if old is not None:
            old.discard()
        for _ in range(MAX_FAILURES):
            track = self._take()
            if track is None:
                if getattr(self.station, "is_library", False) or getattr(self.station, "finite", False):
                    with self.lock:  # The album, list or news has ended.
                        self.desired = "stopped"
                    event("music_finished", speaker=self.speaker or "default", source=self.station.name)
                    return
                break
            if track.prepare():
                self.current = track
                event("music_track", speaker=self.speaker or "default", station=self.station.name,
                    track=track.describe())
                threading.Thread(target=self._prefetch, name="music-prefetch", daemon=True).start()
                return
        self.failures += 1

    def _take(self):
        with self.lock:
            if self.queue:
                return self.queue.popleft()
        self._fill()
        with self.lock:
            return self.queue.popleft() if self.queue else None

    def _fill(self):
        tracks = self.service.playlist(self.station)
        with self.lock:
            self.queue.extend(tracks)

    def _prefetch(self):
        try:
            with self.lock:
                low = len(self.queue) <= QUEUE_LOW
            if low:
                self._fill()
            with self.lock:
                upcoming = self.queue[0] if self.queue else None
            if upcoming is not None:
                upcoming.prepare()
        except Exception as exc:
            failure("music_prefetch_failed", exc, limit=300)

    def _halt(self):
        try:
            if self.loaded:
                self.cast.media_stop()
        except Exception:
            pass
        if self.current is not None:
            self.current.discard()
            self.current = None
        self._clear_queue()


# --- All speakers -------------------------------------------------------------

class Music:
    def __init__(self, pandora=None, *, cast_for=None, autostart=True):
        self.pandora = pandora or Pandora()
        self.cast_for = cast_for or player.player_for
        self.autostart = autostart
        self.lock = threading.Lock()
        self.sessions = {}      # player -> Session
        self.turns = {}         # task id -> (speaker, reply seconds)
        self.directory = None
        self.url_for = None
        self.state_path = None
        self.last = {}          # speaker key -> station token
        self.clock = time.monotonic

    def start(self, data_dir, audio_dir, url_for):
        self.directory = Path(audio_dir)
        self.url_for = url_for
        self.state_path = Path(data_dir) / "music.json"
        for stale in self.directory.glob("music-*"):
            stale.unlink(missing_ok=True)
        try:
            self.last = dict(json.loads(self.state_path.read_text()).get("last", {}))
        except (OSError, ValueError, AttributeError):
            self.last = {}

    def fetch(self, track, *, mp3=False):
        """Download a track for casting: (path, url, content type)."""
        urls = getattr(track.item, "additional_audio_urls", None) or {}
        source = next(iter(urls.values()), None) if AUDIO == "mp3" else None
        path = download(source or track.item.audio_url, self.directory, mp3=mp3)
        return path, self.url_for(path), CONTENT_TYPES[path.suffix]

    def playlist(self, station):
        if getattr(station, "is_news", False):
            return [Track(episode, station.name, fetch=self.fetch) for episode in station.take()]
        if getattr(station, "is_library", False):
            return [Track(_SongItem(song), station.name, fetch=self.fetch) for song in station.take()]
        return [Track(item, station.name, fetch=self.fetch) for item in self.pandora.playlist(station)
                if getattr(item, "audio_url", None)]

    # Sessions
    def session(self, speaker=None):
        """The music on a speaker. When the speaker is unknown and only one is
        playing music, that one."""
        with self.lock:
            live = {cast: session for cast, session in self.sessions.items()
                    if session.desired != "stopped"}
            found = live.get(self.cast_for(speaker))
            if found is None and speaker is None and len(live) == 1:
                found = next(iter(live.values()))
            return found

    def active(self, speaker=None):
        return self.session(speaker) is not None

    def play(self, speaker, station):
        cast = self.cast_for(speaker)
        with self.lock:
            session = self.sessions.get(cast)
            if session is None or session.desired == "stopped":
                session = Session(self, speaker, cast, station)
                self.sessions[cast] = session
                fresh = True
            else:
                fresh = False
        if fresh:
            if self.autostart:
                session.start()
        else:
            session.play_station(station)
        self._remember(speaker, station)
        event("music_play", speaker=speaker or "default", station=station.name)
        return session

    def ended(self, session):
        with self.lock:
            if self.sessions.get(session.cast) is session:
                del self.sessions[session.cast]
        event("music_ended", speaker=session.speaker or "default")

    def last_station(self, speaker):
        token = self.last.get(speaker or "default")
        stations = self.pandora.stations()
        found = next((station for station in stations if station.token == token), None)
        return found or next((s for s in stations if getattr(s, "is_quickmix", False)), None) \
            or (stations[0] if stations else None)

    def _remember(self, speaker, station):
        if not station.token:
            return  # Library selections are not stations to come back to.
        self.last[speaker or "default"] = station.token
        if self.state_path is None:
            return
        try:
            temporary = self.state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"last": self.last}))
            temporary.replace(self.state_path)
        except OSError:
            pass

    # Voice turns share the speaker with the music.
    def _for(self, speaker):
        with self.lock:
            sessions = list(self.sessions.values())
        if speaker is None:
            return sessions
        cast = self.cast_for(speaker)
        return [session for session in sessions if session.cast is cast]

    def on_wake(self, speaker=None):
        """The wake word was heard: quiet the music while the user speaks."""
        now = self.clock()
        for session in self._for(speaker):
            session.hold(now)

    def on_reply(self, task_id, speaker, seconds):
        """The reply to a voice turn is ready; it is seconds long."""
        if task_id:
            with self.lock:
                self.turns[task_id] = (speaker, float(seconds or 0))
                while len(self.turns) > 50:
                    self.turns.pop(next(iter(self.turns)))

    def on_delivered(self, task_id):
        """The speaker has the reply (or there was none): resume after it."""
        with self.lock:
            turn = self.turns.pop(task_id, None) if task_id else None
        speaker, seconds = turn if turn else (None, 0.0)
        at = self.clock() + seconds + RESUME_GUARD
        for session in self._for(speaker):
            session.release(at)


MUSIC = Music()


def start(data_dir, audio_dir, url_for):
    MUSIC.start(data_dir, audio_dir, url_for)
    if LIBRARY.configured():
        LIBRARY.cache = Path(data_dir) / "library.json"
        LIBRARY.load()
        LIBRARY.start()


# --- Voice commands -------------------------------------------------------------

NOT_SET_UP = "Music isn't set up: there's no Pandora login in the settings."
NO_CAST = "Music isn't set up: Cast playback is off. Set PLAYER_ENABLED to 1 in the settings."


def not_set_up():
    """Why Pandora can't play: the missing login, or Cast turned off."""
    return NOT_SET_UP if not (USER and PASSWORD) else NO_CAST
NOTHING = "There's no music playing."
NO_STATIONS = ("You don't have any stations yet. "
               "Say play and an artist or a song, like play Miles Davis, to start one.")
# "play ..." that is not music, for the assistant.
_NOT_MUSIC = re.compile(r"\b(?:game|games|trivia|quiz|questions|story|stories|riddles?|jokes?"
                        r"|podcasts?|audiobooks?|the news|news|timers?|alarms?|reminders?)\b")
_ON = r"(?: on pandora| from pandora)?"
# Which source a "play ..." asks for: "on pandora", "from my library", or either.
_SOURCE = (r"(?:(?P<pandora> on pandora| from pandora| using pandora)"
           r"|(?P<library> from (?:my |the )?(?:music )?library| from my music| in my library"
           r"| from my collection))?")
NO_LIBRARY = "Your music library isn't set up: there's no DLNA server in the settings."


def library_ready():
    return LIBRARY.configured() and player.ENABLED


def _source(match):
    groups = match.groupdict()
    return "pandora" if groups.get("pandora") else "library" if groups.get("library") else None


def library_find(name):
    """A LibrarySource for a spoken song, album or artist, or None."""
    spoken = re.sub(_FILLER, "", skills.normalize(name))
    album = re.fullmatch(r"(?:the )?album (?P<album>.+?)(?: by (?P<artist>.+))?", spoken)
    if album:
        songs = LIBRARY.album(album.group("album"), album.group("artist"))
        return LibrarySource(songs[0].album, songs, spoken=f"the album {songs[0].album}") if songs else None
    title, by, artist = spoken.rpartition(" by ")
    if by:
        artist = re.sub(_FILLER, "", artist)
        if title in {"music", "songs", "some music", "some songs", "something"}:
            songs, found = LIBRARY.artist(artist)
            return LibrarySource(found, songs, spoken=f"songs by {found}") if songs else None
        songs = LIBRARY.song(title, artist)
        return (LibrarySource(f"{songs[0].title} by {songs[0].artist}", songs) if songs else None)
    songs, found = LIBRARY.artist(spoken)
    if songs:
        return LibrarySource(found, songs, spoken=f"songs by {found}")
    songs = LIBRARY.album(spoken)
    if songs:
        return LibrarySource(songs[0].album, songs, spoken=f"the album {songs[0].album}")
    songs = LIBRARY.song(spoken)
    if songs:
        return LibrarySource(f"{songs[0].title} by {songs[0].artist}", songs)
    return None


def _start_library(found):
    MUSIC.play(_speaker(), found)
    return f"Playing {found.spoken}, from your library."


def _speaker():
    return skills.current_speaker()


def _pandora_failed(exc):
    event("pandora_failed", error=f"{type(exc).__name__}: {exc}"[-300:])
    name = type(exc).__name__
    if "Login" in name:
        return "Pandora didn't accept the login. Check the username and password in the settings."
    return "I couldn't reach Pandora just now."


def _start(station):
    MUSIC.play(_speaker(), station)
    if getattr(station, "is_quickmix", False):
        return "Shuffling your stations."
    return f"Playing {station.name}."


@skills.skill("music_stop",
              r"(?:stop|end|turn off|shut off|kill|cancel)(?: the| my)? "
              r"(?:music|pandora|radio|song|playback|stream)"
              r"|stop playing(?: music| pandora| the music)?",
              priority=skills.MEDIA)
def _stop(match, text):
    session = MUSIC.session(_speaker())
    if session is None:
        return NOTHING
    session.stop()
    return "Okay."


# In the alarms band, ahead of timer_stop: a bare "stop" is the music's unless
# an alarm is ringing, in which case this declines and timer_stop has it.
@skills.skill("music_stop_plain",
              r"stop|stop it|stop that|turn it off|shut up|be quiet|quiet|enough|that's enough",
              priority=skills.ALARMS + 10)
def _stop_plain(match, text):
    """Plain "stop" means the music, unless an alarm is ringing or just was."""
    from .timers import TIMERS
    session = MUSIC.session(_speaker())
    if session is None or TIMERS.ringing() or TIMERS.just_silenced():
        return None  # Let the timer skill have it.
    session.stop()
    return "Okay."


@skills.skill("music_pause",
              r"pause(?: the| my)?(?: music| song| pandora| radio| it| this| playback)?",
              priority=skills.MEDIA)
def _pause(match, text):
    session = MUSIC.session(_speaker())
    if session is None:
        return NOTHING
    session.pause()
    return "Paused."


@skills.skill("music_resume",
              r"(?:resume|unpause|continue|keep playing|play again|start again)"
              r"(?: the| my)?(?: music| song| pandora| radio| playing| playback)?"
              r"|(?:play|start)(?: the)? music again",
              priority=skills.MEDIA + 20)
def _resume(match, text):
    session = MUSIC.session(_speaker())
    if session is not None:
        session.resume()
        return "Resuming."
    # Without music, a bare "continue" is probably meant for the assistant.
    spoken = skills.normalize(text)
    if not configured() or not re.search(r"\b(?:music|pandora|radio|song|resume|unpause)\b", spoken):
        return None
    try:
        station = MUSIC.last_station(_speaker())
    except Exception as exc:
        return _pandora_failed(exc)
    return _start(station) if station else None


@skills.skill("music_next",
              r"(?:next|skip)(?: this| the| that)?(?: song| track| one| it)?"
              r"|(?:play )?(?:the )?next (?:song|track)|skip ahead",
              priority=skills.MEDIA + 20)
def _next(match, text):
    session = MUSIC.session(_speaker())
    if session is None:
        return NOTHING
    session.next()
    return "Skipping."


def _feedback(positive):
    session = MUSIC.session(_speaker())
    if session is None:
        return None  # "I like it" is just conversation without music.
    track = session.current
    if getattr(session.station, "is_library", False) or getattr(session.station, "is_news", False):
        return "Thumbs up and down only work on Pandora."
    if track is None or track.is_ad:
        return "There's no song to rate right now."
    try:
        MUSIC.pandora.feedback(track, positive)
    except Exception as exc:
        return _pandora_failed(exc)
    if positive:
        return "Okay, I'll play more like this."
    session.next()
    return "Okay, I won't play that again."


@skills.skill("music_like",
              r"thumbs up|(?:i )?(?:like|love) (?:this|that|it)(?: song| track)?"
              r"|(?:give )?(?:this|that|it)(?: song| track)? (?:a )?thumbs up",
              priority=skills.MEDIA + 20)
def _like(match, text):
    return _feedback(True)


@skills.skill("music_dislike",
              r"thumbs down|(?:i )?(?:don't|do not|hate|dislike)(?: like)? (?:this|that|it)(?: song| track)?"
              r"|(?:give )?(?:this|that|it)(?: song| track)? (?:a )?thumbs down"
              r"|(?:don't|never) play (?:this|that)(?: song)? again",
              priority=skills.MEDIA + 20)
def _dislike(match, text):
    return _feedback(False)


_NOW = r"(?: (?:now|right now|currently|at the moment|on))?"


@skills.skill("music_query",
              r"what(?:'s| is)(?: currently| now)? (?:this|that|playing|this song|that song|the song"
              r"|the current song|this track)(?: called)?" + _NOW
              + r"|what(?:'s| is) the name of (?:this|that|the current) song"
              r"|what song is (?:this|that|playing)" + _NOW
              + r"|what song(?: is| are you)(?: currently)? playing" + _NOW
              + r"|who (?:sings|sang|is singing|is this|performs) (?:this|that)(?: song)?"
              r"|what am i listening to" + _NOW
              + r"|what station is (?:this|playing)" + _NOW
              + r"|what are you playing" + _NOW
              + r"|name (?:this|that) (?:song|tune)", log=False,
              priority=skills.MEDIA + 20)
def _query(match, text):
    session = MUSIC.session(_speaker())
    if session is not None:
        return session.describe()
    # "What is this?" may be about anything; "what song is this?" is not.
    if re.search(r"\b(?:song|track|playing|listening|station|sings|sang|singing|tune)\b",
                 skills.normalize(text)):
        return NOTHING
    return None


@skills.skill("music_stations",
              r"(?:list|read|tell me|name)(?: me)?(?: my| the| all)?(?: my)?(?: pandora)? stations"
              r"|what(?: pandora)? stations (?:do i have|are there|can i play|have i got)"
              r"|what are my(?: pandora)? stations", log=False,
              priority=skills.MEDIA + 20)
def _stations(match, text):
    if not configured():
        return not_set_up()
    try:
        stations = [s for s in MUSIC.pandora.stations(fresh=True) if not getattr(s, "is_quickmix", False)]
    except Exception as exc:
        return _pandora_failed(exc)
    if not stations:
        return NO_STATIONS
    names = [station.name for station in stations]
    spoken = names[:15]
    rest = len(names) - len(spoken)
    reply = f"You have {speech.count(len(names), 'station')}: {speech.join_list(spoken)}."
    return reply + (f" And {speech.count(rest, 'more')}." if rest else "")


@skills.skill("library_shuffle",
              r"(?:play|shuffle|put on)(?: all)?(?: of)? my (?:music|songs|library|music library"
              r"|own music|collection)"
              r"|(?:play|shuffle|put on)(?: some)? (?:music|songs) from (?:my |the )?(?:music )?library",
              priority=skills.MEDIA + 20)
def _library_shuffle(match, text):
    explicit = "library" in skills.normalize(text) or "collection" in skills.normalize(text)
    if not library_ready():
        return NO_LIBRARY if explicit else None  # "shuffle my music" may mean Pandora.
    songs = LIBRARY.everything()
    if not songs:
        return "Your music library is empty." if explicit else None
    MUSIC.play(_speaker(), LibrarySource("your music", songs, spoken="your music"))
    return "Shuffling your music library."


@skills.skill("library_refresh",
              r"(?:refresh|update|rescan|re scan|reload|scan)(?: my| the)?(?: music)? library"
              r"|(?:refresh|update|rescan|reload) my music",
              priority=skills.MEDIA + 20)
def _library_refresh(match, text):
    if not LIBRARY.configured():
        return NO_LIBRARY
    try:
        count = LIBRARY.refresh()
    except Exception as exc:
        event("library_refresh_failed", error=f"{type(exc).__name__}: {exc}"[-300:])
        return "I couldn't reach the music server."
    return f"Done. Your library has {speech.count(count, 'song')}."


@skills.skill("library_count",
              r"how many songs(?: are)?(?: do i have)?(?: in my(?: music)? library)?"
              r"|what(?:'s| is) in my(?: music)? library", log=False,
              priority=skills.MEDIA + 20)
def _library_count(match, text):
    if not LIBRARY.configured():
        return NO_LIBRARY
    songs = LIBRARY.everything()
    artists = {song.artist for song in songs if song.artist}
    albums = {song.album for song in songs if song.album}
    return (f"Your library has {speech.count(len(songs), 'song')} by "
            f"{speech.count(len(artists), 'artist')}, on {speech.count(len(albums), 'album')}.")


@skills.skill("music_shuffle",
              r"shuffle(?: all)?(?: of)?(?: my)?(?: pandora)?(?: stations| music)?"
              r"|play (?:a )?(?:shuffle|quick ?mix)(?: of my stations)?",
              priority=skills.MEDIA + 20)
def _shuffle(match, text):
    if not configured():
        return not_set_up()
    try:
        stations = MUSIC.pandora.stations()
    except Exception as exc:
        return _pandora_failed(exc)
    mix = next((s for s in stations if getattr(s, "is_quickmix", False)), None)
    return _start(mix) if mix else "Pandora didn't offer a shuffle of your stations."


@skills.skill("music_play",
              r"(?:play|start|put on|turn on)(?: some| my| the)? (?:music|pandora|radio|tunes)" + _ON
              + r"|(?:play|put on)(?: me)? (?:something|anything|a song|some songs|songs)"
              + r"|pandora|(?:open|start|play) pandora",
              priority=skills.MEDIA + 20)
def _play_any(match, text):
    if not configured():
        if library_ready() and LIBRARY.everything():
            MUSIC.play(_speaker(), LibrarySource("your music", LIBRARY.everything(),
                                                 spoken="your music"))
            return "Shuffling your music library."
        return not_set_up()
    session = MUSIC.session(_speaker())
    if session is not None:
        session.resume()
        return f"Playing {spoken_station(session.station)}."
    try:
        station = MUSIC.last_station(_speaker())
    except Exception as exc:
        return _pandora_failed(exc)
    return _start(station) if station else NO_STATIONS


def _station_for(name, *, create):
    """(station, created) for a spoken artist, song or genre: an existing
    station for it, else (if create) a new one. None if Pandora has no match."""
    item = find_music(name, MUSIC.pandora.search)
    if item is None:
        return None
    # Pandora names a new station after its seed: "Archspire Radio".
    names = {_clean_name(describe_music(item)), _clean_name(getattr(item, "song_name", None) or "")} - {""}
    existing = next((station for station in MUSIC.pandora.stations()
                     if _clean_name(station.name) in names), None)
    if existing is not None or not create:
        return (existing, False) if existing is not None else None
    station = MUSIC.pandora.create_station(item)
    event("pandora_station_created", station=station.name, seed=describe_music(item))
    return station, True


@skills.skill("music_create",
              r"(?:create|make|start|build|set up|add)(?: me)?(?: a| an)?(?: new)?(?: pandora)? station"
              r" (?:for|from|of|with|based on|like|playing) (?P<name>.+)"
              r"|(?:create|make|build|set up)(?: me)?(?: a| an)?(?: new)? (?P<name2>.+?) station",
              priority=skills.MEDIA + 20)
def _create(match, text):
    if not configured():
        return not_set_up()
    name = match.group("name") or match.group("name2")
    try:
        found = _station_for(name, create=True)
    except Exception as exc:
        return _pandora_failed(exc)
    if found is None:
        return f"I couldn't find {name} on Pandora."
    station, created = found
    said = f"Created {station.name}." if created else f"You already have {station.name}."
    if MUSIC.active(_speaker()):  # Don't interrupt what's playing.
        return f"{said} Say play {station.name} to switch to it."
    MUSIC.play(_speaker(), station)
    return f"{said} Playing it now."


@skills.skill("music_add_seed",
              r"add (?P<name>.+?) to (?:this|the|my)(?: current)? station"
              r"|add (?P<name2>.+?) to (?:the |my )?(?P<station>.+?)(?: station| radio)",
              priority=skills.MEDIA + 20)
def _add_seed(match, text):
    if not configured():
        return None
    name = match.group("name") or match.group("name2")
    try:
        if match.group("station"):
            station = match_station(match.group("station"), MUSIC.pandora.stations())
            if station is None:
                return None  # "add milk to the shopping list" is not about music.
        else:
            session = MUSIC.session(_speaker())
            if session is None:
                return NOTHING
            station = session.station
        if getattr(station, "is_news", False):
            return "That's the news, not a Pandora station."
        if getattr(station, "is_library", False):
            return "This is your own music, not a Pandora station."
        if getattr(station, "is_quickmix", False):
            return "I can't add music to the shuffle. Add it to one of your stations instead."
        item = find_music(name, MUSIC.pandora.search)
        if item is None:
            return f"I couldn't find {name} on Pandora."
        MUSIC.pandora.add_seed(item, station)
    except Exception as exc:
        return _pandora_failed(exc)
    event("pandora_seed_added", station=station.name, seed=describe_music(item))
    return f"Added {describe_music(item)} to {station.name}."


@skills.skill("music_delete_station",
              r"(?:delete|remove)(?: the| my)? (?:this|current|this current) station"
              r"|(?:delete|remove)(?: the| my)? (?P<name>.+?) station"
              r"|(?:delete|remove)(?: the| my)? station (?:called |named )?(?P<name2>.+)",
              priority=skills.MEDIA + 20)
def _delete_station(match, text):
    if not configured():
        return None
    name = match.group("name") or match.group("name2")
    session = MUSIC.session(_speaker())
    try:
        if name:
            station = match_station(name, MUSIC.pandora.stations())
            if station is None:
                return f"You don't have a station called {name}."
        elif session is not None:
            station = session.station
        else:
            return NOTHING
        if getattr(station, "is_news", False):
            return "That's the news, not a Pandora station. Nothing was deleted."
        if getattr(station, "is_library", False):
            return "This is your own music, not a Pandora station. Nothing was deleted."
        if getattr(station, "is_quickmix", False):
            return "The shuffle can't be deleted."
        MUSIC.pandora.delete_station(station)
    except Exception as exc:
        return _pandora_failed(exc)
    event("pandora_station_deleted", station=station.name)
    for other in list(MUSIC.sessions.values()):
        if other.station.token and other.station.token == station.token:
            other.stop()
    return f"Deleted {station.name}."


@skills.skill("music_station",
              r"(?P<verb>play|start|put on|switch to|change to|change the station to|listen to)(?: my| the)?"
              r"(?: some)?(?P<by> (?:music|songs) by)?(?: something like| songs like| music like)?"
              r" (?P<name>.+?)" + _SOURCE,
              priority=skills.MEDIA + 20)
def _play_station(match, text):
    name = match.group("name")
    source = _source(match)
    searching = match.group("verb") in {"play", "put on", "listen to"}
    if source is None and _NOT_MUSIC.search(skills.normalize(name)):
        return None  # "play a game" is for the assistant.
    if source != "pandora" and library_ready() and searching:
        found = library_find(f"music by {name}" if match.group("by") else name)
        if found is not None:
            return _start_library(found)
    if source == "library":
        return f"I couldn't find {name} in your library." if library_ready() else NO_LIBRARY
    if not configured():
        return not_set_up() if source == "pandora" else None  # "play a game" is for the assistant.
    try:
        station = match_station(name, MUSIC.pandora.stations())
        if station is not None:
            return _start(station)
        # Only "play" and friends search Pandora: "start a timer" is not music.
        if (match.group("verb") not in {"play", "put on", "listen to"}
                or _NOT_MUSIC.search(skills.normalize(name))):
            return None
        found = _station_for(name, create=True)
    except Exception as exc:
        return _pandora_failed(exc)
    if found is None:
        return f"I couldn't find {name} on Pandora."
    station, created = found
    MUSIC.play(_speaker(), station)
    if created:
        return f"Starting a new station: {station.name}."
    return f"Playing {station.name}."
