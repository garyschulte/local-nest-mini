"""News bulletins by voice: the newest episode of a news podcast, played like music.

    play the news / what's the news        the first feed (NPR News Now by default)
    play the NPR news / BBC news / play BBC the named feed
    play all the news / news roundup       every feed, one after another; "next" skips one

NEWS_FEEDS lists the feeds as name=url pairs, comma separated, first is the
default; empty turns the news off. The Jetson fetches the feed and downloads
the episode, then casts it like a song, so the speakers never reach the
internet themselves. Pause, resume, next, stop and "what's playing" work as
they do for music, and the news pauses while you talk.
"""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import re
import threading
import time
import urllib.request
import xml.etree.ElementTree as ElementTree

from .config import env_float, env_str
from . import config, music, player, skills, speech
from .log import failure

DEFAULT_FEEDS = ("npr=https://feeds.npr.org/500005/podcast.xml,"
                 "bbc=https://podcasts.files.bbci.co.uk/p02nq0gn.rss")


@config.on_change
def _settings():
    """NEWS_TIMEOUT; rerun when the live settings file changes (NEWS_FEEDS is
    read on each request)."""
    global TIMEOUT
    TIMEOUT = env_float("NEWS_TIMEOUT", 8.0)


_settings()
CACHE_SECONDS = 300
# Other ways of saying a feed's name.
_ALIASES = {"npr": ("npr", "n p r", "national public radio", "npr news now"),
            "bbc": ("bbc", "b b c", "the bbc", "bbc world service", "world service", "global news")}


def feeds():
    """{name: url}, in the order given; NEWS_FEEDS= (empty) turns the news off."""
    raw = env_str("NEWS_FEEDS", DEFAULT_FEEDS)
    found = {}
    for part in raw.split(","):
        name, _, url = part.partition("=")
        name, url = name.strip().lower(), url.strip()
        if name and url.startswith(("http://", "https://")):
            found[name] = url
    return found


def enabled():
    return bool(feeds())


class Episode:
    """A feed's newest episode, shaped like a playlist item for music.Track."""
    is_ad = False
    artist_name = ""

    def __init__(self, show, title, audio_url, published):
        self.show, self.title, self.audio_url, self.published = show, title, audio_url, published
        self.song_name = f"{show}: {title}" if title and title != show else show

    def prepare_playback(self):
        return self


class NewsSource:
    """Episodes played in order, then the news ends."""
    token = None
    is_quickmix = False
    is_library = False
    is_news = True
    finite = True

    def __init__(self, name, episodes):
        self.name = name
        self._episodes = list(episodes)
        self._lock = threading.Lock()
        newest = episodes[0] if episodes else None
        self.where = f"published {say_age(newest.published)}" if newest and newest.published else "from the news"

    def take(self):
        with self._lock:
            episodes, self._episodes = self._episodes, []
        return episodes


_cache = {}
_lock = threading.Lock()


def _fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "local-nest-mini"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:
        return reply.read(8 * 1024 * 1024)


def latest(name, url, now=None):
    """The newest episode in a feed (cached a few minutes)."""
    now = time.time() if now is None else now
    with _lock:
        cached = _cache.get(url)
        if cached and now - cached[0] < CACHE_SECONDS:
            return cached[1]
    root = ElementTree.fromstring(_fetch(url))
    channel = root.find("channel")
    if channel is None:
        raise ValueError("not an RSS feed")
    show = (channel.findtext("title") or name.upper()).strip()
    if len(name) <= 4 and not show.lower().startswith(name):
        show = f"the {name.upper()} {show}"  # "the BBC Global News Podcast"
    best = None
    for item in channel.findall("item"):
        enclosure = item.find("enclosure")
        audio = enclosure.get("url") if enclosure is not None else None
        if not audio or not (enclosure.get("type") or "audio").startswith("audio"):
            continue
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "")
        except (TypeError, ValueError):
            published = None
        if published is not None and published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        title = (item.findtext("title") or "").split(" | ")[0].strip()  # NPR adds " | The latest headlines..."
        episode = Episode(show, title, audio, published)
        if best is None or (published and (best.published is None or published > best.published)):
            best = episode
    if best is None:
        raise ValueError("no audio episodes in the feed")
    with _lock:
        _cache[url] = (now, best)
    return best


def say_age(published, now=None):
    now = now or datetime.now(timezone.utc)
    minutes = max(0, int((now - published).total_seconds() // 60))
    if minutes < 2:
        return "just now"
    if minutes < 60:
        return f"{speech.words(minutes)} minutes ago"
    hours = minutes // 60
    if hours < 24:
        return "an hour ago" if hours == 1 else f"{speech.words(hours)} hours ago"
    days = hours // 24
    return "yesterday" if days == 1 else f"{speech.words(days)} days ago"


def _named(spoken):
    """The feed a spoken name means, or None."""
    spoken = re.sub(r"^the ", "", (spoken or "").strip())
    available = feeds()
    if spoken in available:
        return spoken
    for name, aliases in _ALIASES.items():
        if name in available and spoken in aliases:
            return name
    return None


_VERB = (r"(?:(?:play|start|put on|listen to|turn on|give me|read me|let me hear|let's hear"
         r"|what's|what is|what are)(?: me)? )?")
_KIND = r"(?:news|headlines|news now|news update|news summary|news podcast|news bulletin|hourly news)"
_NEWS = (_VERB + r"(?:the )?(?:latest |current )?(?:(?P<all>all the|all|every) )?"
         r"(?:(?P<name>[a-z][a-z ]*?) )?" + _KIND + r"(?: please| now)?"
         r"|(?:play|put on|listen to) (?:the )?(?P<only>[a-z][a-z ]*?)"
         r"|(?P<roundup>(?:play |give me )?(?:a |the )?news roundup)")


# Ahead of music's "play ..." skills (MEDIA + 20), so "play the news" is not a station.
@skills.skill("news", _NEWS, priority=skills.MEDIA + 10)
def _news(match, text):
    available = feeds()
    if not available:
        return None
    groups = match.groupdict()
    if groups.get("only") is not None:
        name = _named(groups["only"])
        if name is None:
            return None  # "play jazz" is music, not news.
        chosen = [name]
    elif groups.get("all") or groups.get("roundup"):
        chosen = list(available)
    elif groups.get("name"):
        name = _named(groups["name"])
        if name is None:
            return None  # "what's the sports news" is a question for the assistant.
        chosen = [name]
    else:
        chosen = [next(iter(available))]
    if not player.ENABLED:
        return "Playing the news needs Cast playback, which isn't turned on in the settings."
    episodes, failed = [], []
    for name in chosen:
        try:
            episodes.append(latest(name, available[name]))
        except Exception as exc:
            failed.append(name)
            failure("news_feed_failed", exc, limit=300, feed=name)
    if not episodes:
        return "I couldn't get the news just now."
    source = NewsSource(" and ".join(episode.show for episode in episodes), episodes)
    music.MUSIC.play(skills.current_speaker(), source)
    first = episodes[0]
    reply = f"Here's {first.show}"  # "Here's the BBC Global News Podcast"
    if first.published:
        reply += f", from {say_age(first.published)}"
    if len(episodes) > 1:
        reply += f", then {speech.join_list([episode.show for episode in episodes[1:]])}"
    reply += "."
    if failed:
        reply += f" I couldn't get {speech.join_list([name.upper() for name in failed])}."
    return reply
