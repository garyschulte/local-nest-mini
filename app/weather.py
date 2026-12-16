"""Weather by voice, from Open-Meteo (https://open-meteo.com), without the model.

    what's the weather / how's the weather today / weather tomorrow
    what's the weather like on Saturday / this weekend / this week
    what's the weather in Paris tomorrow
    will it rain tomorrow / is it going to snow this weekend / do I need an umbrella
    is it raining / how cold is it outside / what's the high tomorrow

Open-Meteo needs no account or key. Set where you are in .env, by name
(WEATHER_LOCATION=Springfield, Illinois), or by coordinates (WEATHER_LATITUDE
and WEATHER_LONGITUDE). A name is looked up with Open-Meteo's geocoding once.
The speaker asks Open-Meteo, so this is the one built-in command that needs the
internet; the coordinates are all it sends.

Temperatures are in Fahrenheit for places in the United States and Celsius
elsewhere, unless WEATHER_UNITS says fahrenheit or celsius. Answers are spelled
out in words, which the speech models read reliably.
"""

from datetime import date, datetime, timedelta
import json
import re
import threading
import time
import urllib.parse
import urllib.request

from . import config
from .config import env_float, env_str
from . import skills, speech
from .clock import say_time
from .log import failure

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"


@config.on_change
def _settings():
    """The WEATHER_* settings; rerun when the live settings file changes."""
    global LOCATION, LATITUDE, LONGITUDE, UNITS, TIMEOUT, CACHE_SECONDS
    LOCATION = env_str("WEATHER_LOCATION")
    LATITUDE = env_str("WEATHER_LATITUDE")
    LONGITUDE = env_str("WEATHER_LONGITUDE")
    UNITS = env_str("WEATHER_UNITS").lower()
    TIMEOUT = env_float("WEATHER_TIMEOUT", 6.0)
    CACHE_SECONDS = env_float("WEATHER_CACHE_MINUTES", 10.0) * 60


_settings()

NOT_SET_UP = ("I don't know where you are. Set WEATHER_LOCATION in the settings to your town, "
              "or ask about a place, like what's the weather in Paris.")
UNREACHABLE = "I couldn't reach the weather service."

_FAHRENHEIT_COUNTRIES = {"US", "LR", "MM", "BS", "KY", "PW", "FM", "MH", "PR", "GU", "VI", "AS"}
_STATES = {"US", "CA", "AU"}  # where the region names a place better than the country
_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

# WMO weather codes: (words, whether the words are a noun: "with light rain" vs "and cloudy").
_CONDITIONS = {
    0: ("clear", False), 1: ("mostly clear", False), 2: ("partly cloudy", False),
    3: ("cloudy", False), 45: ("foggy", False), 48: ("foggy", False),
    51: ("light drizzle", True), 53: ("drizzle", True), 55: ("heavy drizzle", True),
    56: ("freezing drizzle", True), 57: ("freezing drizzle", True),
    61: ("light rain", True), 63: ("rain", True), 65: ("heavy rain", True),
    66: ("freezing rain", True), 67: ("freezing rain", True),
    71: ("light snow", True), 73: ("snow", True), 75: ("heavy snow", True), 77: ("light snow", True),
    80: ("a few showers", True), 81: ("showers", True), 82: ("heavy showers", True),
    85: ("snow showers", True), 86: ("heavy snow showers", True),
    95: ("thunderstorms", True), 96: ("thunderstorms with hail", True),
    99: ("thunderstorms with hail", True),
}
_RAIN_CODES = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}
_SNOW_CODES = {71, 73, 75, 77, 85, 86}
_STORM_CODES = {95, 96, 99}


class WeatherError(Exception):
    pass


def _fetch_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "local-nest-mini"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:
            return json.load(reply)
    except (OSError, ValueError) as exc:
        raise WeatherError(str(exc)) from None


class Place:
    def __init__(self, latitude, longitude, name=None, region=None, country=None, country_code=None):
        self.latitude, self.longitude = float(latitude), float(longitude)
        self.name, self.region, self.country = name, region, country
        self.country_code = (country_code or "").upper() or None

    def spoken(self, home=None):
        """"Paris, France"; "Springfield, Illinois" when it is in the home country."""
        if not self.name:
            return None
        if home is not None and home.country_code and self.country_code == home.country_code:
            extra = self.region
        elif self.country_code in _STATES and self.region:
            extra = self.region  # "Springfield, Illinois" says enough.
        else:
            extra = self.country
        return f"{self.name}, {extra}" if extra and extra != self.name else self.name


_geocoded = {}
_forecasts = {}
_lock = threading.Lock()


def _search(name, count):
    query = urllib.parse.urlencode({"name": name, "count": count, "language": "en", "format": "json"})
    results = _fetch_json(f"{GEOCODE_URL}?{query}").get("results") or []
    return [result for result in results if "latitude" in result and "longitude" in result]


def _place(result):
    return Place(result["latitude"], result["longitude"], result.get("name"), result.get("admin1"),
                 result.get("country"), result.get("country_code"))


def geocode(name):
    """The best place for a spoken name, or None. Open-Meteo matches the town's
    name only, so "Paris France" is looked up as "Paris" in France."""
    key = re.sub(r"[\s,]+", " ", name).strip().lower()
    if not key:
        return None
    with _lock:
        if key in _geocoded:
            return _geocoded[key]
    found = None
    results = _search(key, 1)
    if results:
        found = _place(results[0])
    else:
        words = key.split()
        for split in range(len(words) - 1, 0, -1):
            town, within = " ".join(words[:split]), " ".join(words[split:])
            for result in _search(town, 20):
                if within in {str(result.get(field, "")).lower()
                              for field in ("admin1", "admin2", "country", "country_code")}:
                    found = _place(result)
                    break
            if found:
                break
    with _lock:
        _geocoded[key] = found
    return found


def configured():
    """Whether the settings name a home location (WEATHER_LOCATION or WEATHER_LATITUDE)."""
    return bool(LOCATION or LATITUDE)


def home():
    """Where the speaker is, from the settings, or None if they don't say."""
    if LATITUDE and LONGITUDE:
        return Place(LATITUDE, LONGITUDE)
    if LOCATION:
        return geocode(LOCATION)
    return None


def fahrenheit(place=None):
    if UNITS in ("f", "fahrenheit", "imperial", "us"):
        return True
    if UNITS in ("c", "celsius", "metric"):
        return False
    return bool(place and place.country_code in _FAHRENHEIT_COUNTRIES)


def forecast(place, use_fahrenheit, now=None):
    """Open-Meteo's current conditions and seven-day forecast, cached a few minutes."""
    now = time.time() if now is None else now
    key = (round(place.latitude, 3), round(place.longitude, 3), use_fahrenheit)
    with _lock:
        cached = _forecasts.get(key)
        if cached and now - cached[0] < CACHE_SECONDS:
            return cached[1]
    query = urllib.parse.urlencode({
        "latitude": f"{place.latitude:.4f}", "longitude": f"{place.longitude:.4f}",
        "current": "temperature_2m,apparent_temperature,weather_code,precipitation,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                 "precipitation_probability_max,snowfall_sum",
        "hourly": "weather_code,precipitation,snowfall,temperature_2m,precipitation_probability",
        "timezone": "auto", "forecast_days": 7,
        "temperature_unit": "fahrenheit" if use_fahrenheit else "celsius",
        "wind_speed_unit": "mph" if use_fahrenheit else "kmh",
    })
    data = _fetch_json(f"{FORECAST_URL}?{query}")
    if not isinstance(data.get("current"), dict) or not isinstance(data.get("daily"), dict):
        raise WeatherError("unexpected reply from Open-Meteo")
    with _lock:
        _forecasts[key] = (now, data)
    return data


# --- Speaking ---------------------------------------------------------------

def say_degrees(value) -> str:
    number = int(round(float(value)))
    return f"minus {speech.words(-number)}" if number < 0 else speech.words(number)


def _degrees(value) -> str:
    spoken = say_degrees(value)
    return f"{spoken} degree{'' if spoken in ('one', 'minus one') else 's'}"


def _condition(code):
    return _CONDITIONS.get(int(code) if code is not None else -1, ("unsettled", False))


def _day(data, index):
    daily = data["daily"]

    def value(name):
        values = daily.get(name) or []
        return values[index] if index < len(values) else None

    return {"date": date.fromisoformat(daily["time"][index]), "code": value("weather_code"),
            "high": value("temperature_2m_max"), "low": value("temperature_2m_min"),
            "rain": value("precipitation_probability_max"), "snow": value("snowfall_sum")}


def _label(index, day):
    return "today" if index == 0 else "tomorrow" if index == 1 else f"{day['date']:%A}"


def _a_percent(chance) -> str:
    """"a forty percent", "an eighty percent"."""
    words = speech.words(int(round(chance)))
    return f"{'an' if words.startswith(('eight', 'eleven')) else 'a'} {words} percent"


def _chance(day):
    if day["rain"] is None or day["rain"] < 20:
        return ""
    kind = "snow" if day["code"] in _SNOW_CODES else "rain"
    return f", and {_a_percent(day['rain'])} chance of {kind}"


def describe_now(data, wind_limit):
    current = data["current"]
    words, noun = _condition(current.get("weather_code"))
    text = f"It's {_degrees(current['temperature_2m'])} {'with' if noun else 'and'} {words}"
    feels = current.get("apparent_temperature")
    if feels is not None and abs(feels - current["temperature_2m"]) >= 5:
        text += f", but it feels like {say_degrees(feels)}"
    if (current.get("wind_speed_10m") or 0) >= wind_limit:
        text += ", and it's windy"
    return text + "."


def describe_day(index, day, *, tonight=False):
    words, noun = _condition(day["code"])
    if tonight:
        return f"Tonight, the low is {say_degrees(day['low'])}{_chance(day)}."
    label = _label(index, day)
    return (f"{label[0].upper()}{label[1:]} will {'bring' if noun else 'be'} {words}, "
            f"with a high of {say_degrees(day['high'])} and a low of {say_degrees(day['low'])}"
            f"{_chance(day)}.")


def describe_rain(index, day, kind):
    label = _label(index, day)
    label = label if index < 2 else f"on {label}"
    if kind == "snow":
        if day["code"] in _SNOW_CODES:
            return f"Yes, there's {_condition(day['code'])[0]} expected {label}."
        if (day["snow"] or 0) > 0:
            return f"Yes, there's some snow expected {label}."
        return f"No snow is expected {label}."
    if kind == "storm":
        if day["code"] in _STORM_CODES:
            return f"Yes, there are {_condition(day['code'])[0]} expected {label}."
        return f"No storms are expected {label}."
    chance = day["rain"]
    if chance is None:
        return (f"Yes, there's {_condition(day['code'])[0]} expected {label}."
                if day["code"] in _RAIN_CODES else f"It doesn't look like it will rain {label}.")
    percent = f"{_a_percent(chance)} chance of rain {label}"
    if chance >= 60:
        return f"Yes, probably. There's {percent}."
    if chance >= 30:
        return f"Maybe. There's {percent}."
    return f"Probably not. There's {'only ' if chance else ''}{percent}."


# --- Which days a question is about -----------------------------------------

_WHEN = (r"(?:for |on )?(?:right now|now|currently|at the moment|outside|today|later today|later"
         r"|this morning|this afternoon|this evening|tonight"
         r"|tomorrow(?: morning| afternoon| evening| night)?"
         r"|(?:on |for )?(?:this |the |next )?(?:weekend|" + "|".join(_DAYS) + r")"
         r"|(?:for |over )?(?:this |the |the next |the coming )?(?:week|few days|next few days|week ahead)"
         r"|this week|next week)")


def _when(text, data):
    """[(index, tonight)] for the days asked about; [] means right now."""
    text = (text or "").strip()
    if not text or re.search(r"\b(now|currently|moment|outside)\b", text):
        return []
    dates = [date.fromisoformat(value) for value in data["daily"]["time"]]
    if "tonight" in text:
        return [(0, True)]
    if "tomorrow" in text:
        return [(1, False)] if len(dates) > 1 else []
    if "weekend" in text:
        days = [index for index, day in enumerate(dates) if day.weekday() >= 5]
        if dates[0].weekday() == 6:  # Sunday: the weekend is today.
            days = [0]
        return [(index, False) for index in days[:2]]
    if re.search(r"\b(week|few days)\b", text):
        return [(index, False) for index in range(len(dates))]
    for weekday, name in enumerate(_DAYS):
        if name in text:
            first = 1 if "next" in text else 0
            for index in range(first, len(dates)):
                if dates[index].weekday() == weekday:
                    return [(index, False)]
            return []
    return [(0, False)]  # today, this morning, later...


# --- Skills -----------------------------------------------------------------

_SUFFIX = rf"(?: (?P<w1>{_WHEN}))?(?: (?:in|for) (?P<place>(?!{_WHEN}$).+?))?(?: (?P<w2>{_WHEN}))?"

_GENERAL = (r"(?:(?:(?:what's|what is|how's|how is|what about|tell me|give me|get me|check|"
            r"let me (?:know|hear)) )?(?:the |(?P<w0>today|tomorrow|tonight)'s )?"
            r"(?:weather|forecast|weather forecast|weather report)"
            r"(?: (?:going to be|gonna be|supposed to be|be|like|looking|look|looking like|look like"
            r"|forecast|report))*"
            r"|what (?:does|will) the (?:weather|forecast) (?:be|look)(?: like)?"
            r"|(?:what's|what is|how's|how is) it (?:like |looking )?outside)") + _SUFFIX

_RAIN = (r"(?:(?:will it|is it (?:going to|gonna|supposed to|expected to|likely to)"
         r"|(?:is there|what's the|what is the|are there|any) (?:a |any )?chances? (?:of|that it will|it will|it'll)"
         r"|should i expect|are we (?:going to|gonna) (?:get|have)|will we (?:get|have)) "
         r"(?P<kind>rain|snow|storm|storms|thunderstorms|showers)"
         r"|(?:do|will|should) i (?:need|want|bring|take) (?:an|my) umbrella)") + _SUFFIX

_RAINING = (r"is it (?P<kind>raining|snowing|storming|pouring)"
            r"(?: (?:right now|now|outside|at the moment))?(?: in (?P<place>.+?))?(?: (?:right now|now|outside))?")

_TEMPERATURE = (r"(?:(?:what's|what is|what will be) the (?:current |outside |outdoor )?(?:temperature|temp)"
                r"(?: (?:going to be|gonna be|be|outside))*"
                r"|how (?:hot|cold|warm|chilly) (?:is it|will it be|is it going to be|is it gonna be|it is)"
                r"(?: outside| out)?"
                r"|(?:what's|what is|what will be) the (?P<extreme>high|low)(?: temperature| temp)?)") + _SUFFIX

_WIND_MPH, _WIND_KMH = 20, 32


def _lookup(match):
    """(place, data, home) for a question, or a reply to speak instead."""
    spoken_place = (match.groupdict().get("place") or "").strip()
    try:
        here = home()
        if spoken_place:
            place = geocode(spoken_place)
            if place is None:
                return f"I couldn't find a place called {spoken_place}."
        elif here is None:
            return NOT_SET_UP
        else:
            place = here
        return place, forecast(place, fahrenheit(here or place)), here
    except WeatherError as exc:
        failure("weather_failed", exc, limit=300)
        return UNREACHABLE


def _intro(place, here):
    if place is here:
        return ""
    name = place.spoken(here)
    return f"In {name}: " if name else ""


def _when_text(match):
    return " ".join(value for value in (match.groupdict().get(key) for key in ("w0", "w1", "w2")) if value)


@skills.skill("weather", _GENERAL, log=False, priority=skills.WEATHER)
def _weather(match, text):
    found = _lookup(match)
    if isinstance(found, str):
        return found
    place, data, here = found
    when = _when_text(match)
    days = _when(when, data)
    wind = _WIND_MPH if fahrenheit(here or place) else _WIND_KMH
    if not days:
        reply = describe_now(data, wind)
        if not when:  # "what's the weather": now, and the rest of today.
            today = _day(data, 0)
            reply += (f" Today's high is {say_degrees(today['high'])} and the low "
                      f"{say_degrees(today['low'])}{_chance(today)}.")
        return _intro(place, here) + reply
    return _intro(place, here) + " ".join(
        describe_day(index, _day(data, index), tonight=tonight) for index, tonight in days)


@skills.skill("weather_rain", _RAIN, log=False, priority=skills.WEATHER)
def _rain(match, text):
    found = _lookup(match)
    if isinstance(found, str):
        return found
    place, data, here = found
    kind = match.group("kind") or "rain"
    kind = "snow" if kind == "snow" else "storm" if "storm" in kind else "rain"
    days = _when(_when_text(match), data) or [(0, False)]
    return _intro(place, here) + " ".join(describe_rain(index, _day(data, index), kind)
                                          for index, _tonight in days)


@skills.skill("weather_raining", _RAINING, log=False, priority=skills.WEATHER)
def _raining(match, text):
    found = _lookup(match)
    if isinstance(found, str):
        return found
    place, data, here = found
    asked = match.group("kind")
    code = data["current"].get("weather_code")
    words, noun = _condition(code)
    falling = code in _RAIN_CODES or code in _SNOW_CODES or (data["current"].get("precipitation") or 0) > 0
    wanted = _SNOW_CODES if asked == "snowing" else _STORM_CODES if asked == "storming" else _RAIN_CODES
    if code in wanted:
        reply = f"Yes, there's {words} right now."
    elif falling and noun:
        reply = f"No, but there's {words} right now."
    else:
        reply = f"No, it's {words} right now." if not noun else f"No. Right now there's {words}."
    return _intro(place, here) + reply


@skills.skill("weather_temperature", _TEMPERATURE, log=False, priority=skills.WEATHER)
def _temperature(match, text):
    found = _lookup(match)
    if isinstance(found, str):
        return found
    place, data, here = found
    extreme = match.group("extreme")
    days = _when(_when_text(match), data)
    if not days and not extreme:
        current = data["current"]
        reply = f"It's {_degrees(current['temperature_2m'])}"
        feels = current.get("apparent_temperature")
        if feels is not None and abs(feels - current["temperature_2m"]) >= 5:
            reply += f", but it feels like {say_degrees(feels)}"
        return _intro(place, here) + reply + "."
    parts = []
    for index, tonight in days or [(0, False)]:
        day = _day(data, index)
        label = "tonight" if tonight else _label(index, day)
        label = label if index < 2 or tonight else f"on {label}"
        if extreme == "high":
            parts.append(f"The high {label} is {say_degrees(day['high'])}.")
        elif extreme == "low" or tonight:
            parts.append(f"The low {label} is {say_degrees(day['low'])}.")
        else:
            parts.append(f"The high {label} is {say_degrees(day['high'])}, "
                         f"and the low {say_degrees(day['low'])}.")
    return _intro(place, here) + " ".join(parts)


# --- When rain starts and stops, from the hourly forecast --------------------

STOP_HORIZON_HOURS = 48
DRY_HOURS = 2  # a dry spell this long counts as the rain letting up


def _hours(data, kind):
    """[(local time, wet)] from the current hour on. Hourly times are local to
    the place (timezone=auto), like current.time."""
    hourly = data.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        raise WeatherError("no hourly forecast")
    now = datetime.fromisoformat(data["current"]["time"]).replace(minute=0, second=0)

    def column(name):
        values = hourly.get(name) or []
        return [values[i] if i < len(values) and values[i] is not None else 0 for i in range(len(times))]

    codes, rain, snow = column("weather_code"), column("precipitation"), column("snowfall")
    hours = []
    for index, stamp in enumerate(times):
        moment = datetime.fromisoformat(stamp)
        if moment < now:
            continue
        if kind == "snow":
            wet = codes[index] in _SNOW_CODES or snow[index] > 0
        else:
            wet = codes[index] in _RAIN_CODES | _SNOW_CODES or rain[index] >= 0.1
        hours.append((moment, wet))
    if hours and kind == "snow":
        hours[0] = (hours[0][0], hours[0][1] or data["current"].get("weather_code") in _SNOW_CODES)
    elif hours:
        current = data["current"]
        hours[0] = (hours[0][0], hours[0][1] or current.get("weather_code") in _RAIN_CODES | _SNOW_CODES
                    or (current.get("precipitation") or 0) > 0)
    return hours


def _at(moment, now):
    """"around four o'clock in the afternoon", "tomorrow around ...", "on Saturday around ..."."""
    days = (moment.date() - now.date()).days
    day = "" if days == 0 else "tomorrow " if days == 1 else f"on {moment:%A} "
    return f"{day}around {say_time(moment)}"


def _first(hours, wet, start=0, run=1):
    """Index of the first hour from start beginning `run` hours with that wetness."""
    for index in range(start, len(hours)):
        window = hours[index:index + run]
        if all(hour_wet == wet for _moment, hour_wet in window):
            return index
    return None


def describe_until(data, kind):
    """When the rain (or snow) now falling should stop."""
    hours = _hours(data, kind)
    falling, noun = ("snowing", "snow") if kind == "snow" else ("raining", "rain")
    now = hours[0][0]
    if not hours[0][1]:
        again = _first(hours[:13], True)
        if again is None:
            return f"It isn't {falling} right now, and none is expected in the next twelve hours."
        return f"It isn't {falling} right now, but it should start {_at(hours[again][0], now)}."
    dry = _first(hours[:STOP_HORIZON_HOURS + 1], False, 1, DRY_HOURS)
    if dry is None:
        return f"It looks like it'll keep {falling} for at least the next two days."
    reply = ("The {noun} should let up within the hour." if dry == 1
             else "The {noun} should let up {at}.").format(noun=noun, at=_at(hours[dry][0], now))
    again = _first(hours[:dry + 13], True, dry)
    if again is not None:
        reply += f" It should start again {_at(hours[again][0], now)}."
    return reply


def describe_start(data, kind):
    """When rain (or snow) should next start."""
    hours = _hours(data, kind)
    falling, noun = ("snowing", "snow") if kind == "snow" else ("raining", "rain")
    if hours[0][1]:
        return f"It's {falling} now. " + describe_until(data, kind)
    start = _first(hours, True)
    if start is None:
        return f"No {noun} is expected in the next week."
    if start == 1:
        return f"The {noun} should start within the hour."
    return f"The {noun} should start {_at(hours[start][0], hours[0][0])}."


_WHEN_WILL = r"(?:when(?:'s| is| will| does| should)|is) (?:it|the (?P<noun>rain|snow|storm|storms|showers))" \
             r"(?: (?:going to|gonna|supposed to|expected to|likely to))? "
_UNTIL = (r"(?:" + _WHEN_WILL +
          r"(?:stop|end|let up|clear up|clear|ease up|ease off|be over|finish|quit|go away|break"
          r"|stopping|ending|letting up|clearing up|going away)"
          r"(?: (?P<verb>raining|snowing|pouring))?"
          r"|how long (?:will|is|does) (?:it|the (?P<noun2>rain|snow))(?: (?:going to|gonna))?"
          r"(?: (?:keep|continue|go on|last|stay))?(?: (?P<verb2>raining|snowing|rain|snow|for))?)") + _SUFFIX
_START = (r"(?:" + _WHEN_WILL +
          r"(?:start(?: (?P<verb>raining|snowing))?|begin|rain|snow|come|arrive|get here|be here|hit"
          r"|coming|arriving|starting|getting here|due)"
          r"|when(?:'s| is) the next (?P<noun2>rain|snow))") + _SUFFIX


def _kind(match):
    said = " ".join(value for key, value in match.groupdict().items()
                    if key.startswith(("noun", "verb")) and value)
    if not said:
        said = match.group(0)
    return "snow" if "snow" in said else "rain"


@skills.skill("weather_until", _UNTIL, log=False, priority=skills.WEATHER)
def _until(match, text):
    found = _lookup(match)
    if isinstance(found, str):
        return found
    place, data, here = found
    try:
        return _intro(place, here) + describe_until(data, _kind(match))
    except WeatherError:
        return UNREACHABLE


@skills.skill("weather_start", _START, log=False, priority=skills.WEATHER)
def _start(match, text):
    found = _lookup(match)
    if isinstance(found, str):
        return found
    place, data, here = found
    try:
        return _intro(place, here) + describe_start(data, _kind(match))
    except WeatherError:
        return UNREACHABLE


# --- Hour by hour ------------------------------------------------------------

MAX_SLOTS = 8


def _hour_phrase(moment):
    hour = moment.hour
    if hour == 0:
        return "midnight"
    if hour == 12:
        return "noon"
    part = ("in the morning" if hour < 12 else "in the afternoon" if hour < 18
            else "in the evening" if hour < 22 else "at night")
    return f"{speech.words(hour % 12)} {part}"


def _window(when, now):
    """(label, first hour, end) for the part of a day asked about."""
    text = (when or "").strip()
    today = now.replace(hour=0)
    if "tomorrow" in text:
        day, label = today + timedelta(days=1), "Tomorrow"
    else:
        day, label = None, None
        for weekday, name in enumerate(_DAYS):
            if name in text:
                ahead = (weekday - now.weekday()) % 7 or (7 if "next" in text else 0)
                day, label = today + timedelta(days=ahead), f"On {name.capitalize()}"
    if day is not None and day.date() != now.date():
        for part, (start, end) in (("morning", (6, 12)), ("afternoon", (12, 18)),
                                   ("evening", (18, 24)), ("night", (18, 24))):
            if part in text:
                return f"{label} {'night' if part == 'night' else 'in the ' + part}", \
                    day + timedelta(hours=start), day + timedelta(hours=end)
        return label, day + timedelta(hours=6), day + timedelta(hours=24)
    first = now + timedelta(hours=1)
    for part, (start, end) in (("morning", (6, 12)), ("afternoon", (12, 18)),
                               ("evening", (18, 24)), ("tonight", (18, 30))):
        if part in text:
            begin = max(first, today + timedelta(hours=start))
            finish = today + timedelta(hours=end)
            if begin < finish:
                return None, begin, finish
    end = today + timedelta(hours=24)
    if end - first < timedelta(hours=4):  # late in the evening: through the night
        end = first + timedelta(hours=9)
    return None, first, end


def describe_hourly(data, when):
    hourly = data.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        raise WeatherError("no hourly forecast")
    now = datetime.fromisoformat(data["current"]["time"]).replace(minute=0, second=0)
    label, start, end = _window(when, now)
    span = (end - start).total_seconds() / 3600
    step = 1 if span <= 4 else 2 if span <= 10 else 3
    index = {stamp: i for i, stamp in enumerate(times)}

    def value(name, i):
        values = hourly.get(name) or []
        return values[i] if i < len(values) else None

    parts = []
    moment = start
    while moment < end and len(parts) < MAX_SLOTS:
        i = index.get(f"{moment:%Y-%m-%dT%H:%M}")
        if i is not None and value("temperature_2m", i) is not None:
            words, noun = _condition(value("weather_code", i))
            text = (f"{_hour_phrase(moment)}, {say_degrees(value('temperature_2m', i))} "
                    f"{'with' if noun else 'and'} {words}")
            chance = value("precipitation_probability", i)
            if chance is not None and chance >= 30:
                text += f", {_a_percent(chance)} chance of rain"
            parts.append(text)
        moment += timedelta(hours=step)
    if not parts:
        return "I don't have an hourly forecast for then."
    sentences = [f"At {part}." for part in parts]
    return (f"{label}: " if label else "") + " ".join(sentences)


_HOURLY = (r"(?:(?:(?:what's|what is|give me|tell me|read me|get me|what does) )?(?:the |an )?"
           r"(?:hourly|hour by hour)(?: weather)?(?: forecast| weather)?(?: look like| like)?"
           r"|(?:what's|what is|how's|how is) the (?:weather|forecast)(?: going to be| looking| like)*"
           r" (?:hour by hour|by the hour|by hour|each hour|every hour)"
           r"|(?:the )?(?:weather|forecast) (?:hour by hour|by the hour))") + _SUFFIX


@skills.skill("weather_hourly", _HOURLY, log=False, priority=skills.WEATHER)
def _hourly(match, text):
    found = _lookup(match)
    if isinstance(found, str):
        return found
    place, data, here = found
    try:
        return _intro(place, here) + describe_hourly(data, _when_text(match))
    except WeatherError:
        return UNREACHABLE
