"""Your own music, from a DLNA (UPnP) media server on the LAN.

The server is read with the standard ContentDirectory service: one search
for every audio item gives title, artist, album, track number and the HTTP
address of the file. That index is kept in memory and in DATA_DIR/library.json,
refreshed every LIBRARY_REFRESH_HOURS and on "refresh my music library".

Set DLNA_URL to the server's description document, for MiniDLNA usually
http://<server>:8200/rootDesc.xml. Files are found by their tags (artist,
album, title, track number), not their folder names.

Music playback (app.music) plays what this finds: "play I will survive by
Cake", "play the album Fashion Nugget", "play some Cake", "shuffle my music".
"""

from dataclasses import asdict, dataclass
import difflib
import html
import json
from pathlib import Path
import random
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from . import config
from .config import env_float, env_str
from . import skills
from .log import event



@config.on_change
def _settings():
    """DLNA_URL, LIBRARY_REFRESH_HOURS and DLNA_TIMEOUT; rerun when the live
    settings file changes."""
    global DLNA_URL, REFRESH_SECONDS, TIMEOUT
    DLNA_URL = env_str("DLNA_URL")
    REFRESH_SECONDS = env_float("LIBRARY_REFRESH_HOURS", 6.0) * 3600
    TIMEOUT = env_float("DLNA_TIMEOUT", 15.0)


_settings()
PAGE = 200
SERVICE = "urn:schemas-upnp-org:service:ContentDirectory:1"
NS = {"didl": "urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/",
      "dc": "http://purl.org/dc/elements/1.1/",
      "upnp": "urn:schemas-upnp-org:metadata-1-0/upnp/",
      "device": "urn:schemas-upnp-org:device-1-0"}


@dataclass
class Song:
    title: str
    artist: str
    album: str
    number: int
    url: str
    seconds: float = 0.0


def _seconds(duration):
    """'0:03:12.000' -> 192.0"""
    try:
        parts = [float(part) for part in (duration or "").split(":")]
    except ValueError:
        return 0.0
    total = 0.0
    for part in parts:
        total = total * 60 + part
    return total


def parse_didl(text):
    """Audio items from a DIDL-Lite document."""
    root = ET.fromstring(text)
    songs = []
    for item in root.findall("didl:item", NS):
        kind = item.findtext("upnp:class", "", NS)
        if not kind.startswith("object.item.audioItem"):
            continue
        res = next((r for r in item.findall("didl:res", NS)
                    if (r.text or "").startswith("http")), None)
        if res is None:
            continue
        artist = (item.findtext("upnp:artist", "", NS) or item.findtext("dc:creator", "", NS)).strip()
        try:
            number = int(item.findtext("upnp:originalTrackNumber", "0", NS) or 0)
        except ValueError:
            number = 0
        songs.append(Song(title=(item.findtext("dc:title", "", NS) or "").strip(),
                          artist=artist, album=(item.findtext("upnp:album", "", NS) or "").strip(),
                          number=number, url=res.text.strip(), seconds=_seconds(res.get("duration"))))
    return songs


class Server:
    """Minimal ContentDirectory client: description, Search, Browse."""

    def __init__(self, description_url, timeout=None):
        self.description_url = description_url
        self._timeout = timeout
        self._control = None

    @property
    def timeout(self):
        return self._timeout or TIMEOUT

    def control_url(self):
        if self._control is None:
            with urllib.request.urlopen(self.description_url, timeout=self.timeout) as reply:
                root = ET.fromstring(reply.read())
            path = None
            for service in root.iter(f"{{{NS['device']}}}service"):
                if service.findtext("device:serviceType", "", NS).startswith(
                        "urn:schemas-upnp-org:service:ContentDirectory:"):
                    path = service.findtext("device:controlURL", "", NS)
                    break
            if not path:
                raise RuntimeError("The DLNA server has no ContentDirectory service")
            self._control = urllib.parse.urljoin(self.description_url, path)
        return self._control

    def _soap(self, action, arguments):
        body = ('<?xml version="1.0" encoding="utf-8"?>'
                '<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/" '
                's:encodingStyle="http://schemas.xmlsoap.org/soap/encoding/"><s:Body>'
                f'<u:{action} xmlns:u="{SERVICE}">'
                + "".join(f"<{key}>{html.escape(str(value))}</{key}>" for key, value in arguments.items())
                + f"</u:{action}></s:Body></s:Envelope>")
        request = urllib.request.Request(self.control_url(), body.encode(), {
            "Content-Type": 'text/xml; charset="utf-8"', "SOAPACTION": f'"{SERVICE}#{action}"'})
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:
            root = ET.fromstring(reply.read())
        result = next(root.iter("Result"), None)
        total = next(root.iter("TotalMatches"), None)
        returned = next(root.iter("NumberReturned"), None)
        return ((result.text or "") if result is not None else "",
                int(total.text) if total is not None and total.text else 0,
                int(returned.text) if returned is not None and returned.text else 0)

    def songs(self):
        """Every audio item the server has."""
        songs, start = [], 0
        while True:
            result, total, returned = self._soap("Search", {
                "ContainerID": "0", "SearchCriteria": 'upnp:class derivedfrom "object.item.audioItem"',
                "Filter": "*", "StartingIndex": start, "RequestedCount": PAGE, "SortCriteria": ""})
            if result:
                songs.extend(parse_didl(result))
            start += returned
            if not returned or start >= total:
                return songs


def _plain(text):
    text = skills.normalize(text or "")
    return re.sub(r"^(?:the|a|an) ", "", text)


def similar(a, b):
    a, b = _plain(a), _plain(b)
    if not a or not b:
        return 0.0
    squash = lambda text: re.sub(r"[^a-z0-9]", "", text)
    return max(difflib.SequenceMatcher(None, a, b).ratio(),
               difflib.SequenceMatcher(None, squash(a), squash(b)).ratio())


class Library:
    def __init__(self, server=None, *, cache=None):
        self.server = server if server is not None else (Server(DLNA_URL) if DLNA_URL else None)
        self.cache = Path(cache) if cache else None
        self.songs = []
        self.refreshed_at = 0.0
        self.lock = threading.Lock()
        self._thread = None
        self._wake = threading.Event()

    def configured(self):
        return self.server is not None

    def use(self, url):
        """Switch to the DLNA server at url (none when empty) if it is another
        one: forget the old server's songs and index the new one."""
        current = getattr(self.server, "description_url", None)
        if (url or None) == current:
            return
        with self.lock:
            self.server = Server(url) if url else None
            self.songs = []
            self.refreshed_at = 0.0
        event("library_server_changed", configured=self.configured())
        self.start()
        self._wake.set()

    def load(self):
        if self.cache is None:
            return
        try:
            data = json.loads(self.cache.read_text())
            self.songs = [Song(**song) for song in data.get("songs", [])]
            self.refreshed_at = float(data.get("refreshed_at", 0))
        except (OSError, ValueError, TypeError):
            self.songs = []

    def refresh(self):
        server = self.server
        songs = server.songs()
        with self.lock:
            if self.server is not server:  # switched to another server meanwhile
                return 0
            self.songs = songs
            self.refreshed_at = time.time()
        if self.cache is not None:
            temporary = self.cache.with_suffix(".tmp")
            temporary.write_text(json.dumps({"refreshed_at": self.refreshed_at,
                                             "songs": [asdict(song) for song in songs]}))
            temporary.replace(self.cache)
        event("library_refreshed", songs=len(songs))
        return len(songs)

    def start(self):
        """Refresh now and then every REFRESH_SECONDS, in the background."""
        if not self.configured() or self._thread is not None:
            return
        def run():
            while True:
                if self.server is not None and (
                        time.time() - self.refreshed_at >= REFRESH_SECONDS or not self.songs):
                    try:
                        self.refresh()
                    except Exception as exc:
                        event("library_refresh_failed", error=f"{type(exc).__name__}: {exc}"[-300:])
                self._wake.wait(min(REFRESH_SECONDS, 600))
                self._wake.clear()
        self._thread = threading.Thread(target=run, name="library", daemon=True)
        self._thread.start()

    # Lookups. Each returns songs in play order, or [] when nothing is close.
    def _all(self):
        with self.lock:
            return list(self.songs)

    def song(self, title, artist=None):
        """A song by title (and artist): the song, then more by that artist."""
        scored = []
        for song in self._all():
            likeness = similar(title, song.title)
            if artist:
                likeness = (likeness + similar(artist, song.artist)) / 2
            scored.append((likeness, song))
        if not scored:
            return []
        likeness, best = max(scored, key=lambda entry: entry[0])
        if likeness < 0.8:
            return []
        rest = [song for song in self._all() if song.artist == best.artist and song is not best]
        random.shuffle(rest)
        return [best, *rest]

    def album(self, name, artist=None):
        albums = {}
        for song in self._all():
            if song.album:
                albums.setdefault((song.album, song.artist if artist else ""), []).append(song)
        best, best_likeness = None, 0.0
        for (album, by), songs in albums.items():
            likeness = similar(name, album)
            if artist:
                likeness = (likeness + similar(artist, by)) / 2
            if likeness > best_likeness:
                best, best_likeness = songs, likeness
        if best is None or best_likeness < 0.8:
            return []
        return sorted(best, key=lambda song: (song.number or 999, song.title))

    def artist(self, name):
        artists = {song.artist for song in self._all() if song.artist}
        if not artists:
            return [], None
        likeness, best = max((similar(name, artist), artist) for artist in artists)
        if likeness < 0.8:
            return [], None
        songs = [song for song in self._all() if song.artist == best]
        random.shuffle(songs)
        return songs, best

    def everything(self):
        songs = self._all()
        random.shuffle(songs)
        return songs


LIBRARY = Library()


@config.on_change
def _follow_dlna_url():
    LIBRARY.use(DLNA_URL)
