import os
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import clock, help_topics, music, skills, timers, volume, weather  # noqa: F401

# Monday the 14th through Sunday the 20th.
FORECAST = {
    "current": {"temperature_2m": 41.4, "apparent_temperature": 34.0, "weather_code": 2,
                "precipitation": 0.0, "wind_speed_10m": 8.0},
    "daily": {
        "time": [f"2026-12-{day}" for day in range(14, 21)],
        "weather_code": [2, 61, 3, 0, 73, 95, 1],
        "temperature_2m_max": [50.2, 47.0, 45.0, 44.0, 33.0, 52.0, 48.0],
        "temperature_2m_min": [32.1, 38.0, 36.0, 30.0, -3.4, 40.0, 35.0],
        "precipitation_probability_max": [10, 80, 40, 0, 90, 70, 5],
        "snowfall_sum": [0, 0, 0, 0, 3.0, 0, 0],
    },
}
PLACES = {
    "springfield illinois": None,
    "springfield": [
        {"latitude": 37.2, "longitude": -93.3, "name": "Springfield", "admin1": "Missouri",
         "country": "United States", "country_code": "US"},
        {"latitude": 39.8, "longitude": -89.6, "name": "Springfield", "admin1": "Illinois",
         "country": "United States", "country_code": "US"}],
    "paris": [{"latitude": 48.85, "longitude": 2.35, "name": "Paris", "admin1": "Île-de-France",
               "country": "France", "country_code": "FR"}],
    "chicago": [{"latitude": 41.85, "longitude": -87.65, "name": "Chicago", "admin1": "Illinois",
                 "country": "United States", "country_code": "US"}],
}


class FakeOpenMeteo:
    def __init__(self, fail=False):
        self.fail = fail
        self.requests = []

    def __call__(self, url):
        self.requests.append(url)
        if self.fail:
            raise weather.WeatherError("offline")
        parts = urlsplit(url)
        query = {key: values[0] for key, values in parse_qs(parts.query).items()}
        if parts.hostname.startswith("geocoding"):
            results = PLACES.get(query["name"])
            return {"results": results[: int(query["count"])]} if results else {}
        self.units = query["temperature_unit"]
        return FORECAST


class WeatherTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeOpenMeteo()
        weather._geocoded.clear()
        weather._forecasts.clear()
        for patcher in (patch.object(weather, "_fetch_json", self.api),
                        patch.object(weather, "LOCATION", "Springfield, Illinois"),
                        patch.object(weather, "LATITUDE", ""), patch.object(weather, "LONGITUDE", ""),
                        patch.object(weather, "UNITS", "")):
            patcher.start()
            self.addCleanup(patcher.stop)

    def say(self, text):
        found = skills.handle(text)
        self.assertIsNotNone(found, text)
        self.assertTrue(found[0].startswith("weather"), found)
        return found[1]

    def test_current_weather_and_today(self):
        reply = self.say("What's the weather like?")
        self.assertEqual(reply, "It's forty one degrees and partly cloudy, but it feels like thirty four. "
                                "Today's high is fifty and the low thirty two.")
        self.assertEqual(self.api.units, "fahrenheit")  # The place is in the United States.
        self.assertEqual(self.say("how's the weather right now"),
                         "It's forty one degrees and partly cloudy, but it feels like thirty four.")

    def test_home_is_found_by_town_and_region(self):
        self.say("weather")
        place = weather.home()
        self.assertEqual((place.latitude, place.longitude), (39.8, -89.6))
        geocodes = [url for url in self.api.requests if "geocoding" in url]
        self.say("weather")
        self.assertEqual(len([url for url in self.api.requests if "geocoding" in url]), len(geocodes))
        self.assertEqual(len([url for url in self.api.requests if "forecast" in url]), 1)  # cached

    def test_days(self):
        self.assertEqual(self.say("what's the weather tomorrow"),
                         "Tomorrow will bring light rain, with a high of forty seven and a low of "
                         "thirty eight, and an eighty percent chance of rain.")
        self.assertEqual(self.say("what's the forecast for thursday"),
                         "Thursday will be clear, with a high of forty four and a low of thirty.")
        self.assertIn("Friday will bring snow, with a high of thirty three and a low of minus three, "
                      "and a ninety percent chance of snow.", self.say("what's the weather going to be like on friday"))
        self.assertTrue(self.say("tomorrow's forecast").startswith("Tomorrow will bring light rain"))
        weekend = self.say("how's the weather looking this weekend")
        self.assertTrue(weekend.startswith("Saturday will bring thunderstorms"), weekend)
        self.assertIn("Sunday will be mostly clear", weekend)
        self.assertEqual(self.say("what's the weather tonight"),
                         "Tonight, the low is thirty two.")
        self.assertEqual(len(self.say("what's the forecast for the week").split(". ")), 7)

    def test_other_places(self):
        self.assertEqual(self.say("what's the weather in paris tomorrow"),
                         "In Paris, France: Tomorrow will bring light rain, with a high of forty seven "
                         "and a low of thirty eight, and an eighty percent chance of rain.")
        self.assertTrue(self.say("what is the weather like in chicago").startswith(
            "In Chicago, Illinois: It's forty one"))
        self.assertEqual(self.say("what's the weather in atlantis"),
                         "I couldn't find a place called atlantis.")

    def test_rain_and_snow(self):
        self.assertEqual(self.say("will it rain tomorrow"),
                         "Yes, probably. There's an eighty percent chance of rain tomorrow.")
        self.assertEqual(self.say("is it going to rain today"),
                         "Probably not. There's only a ten percent chance of rain today.")
        self.assertEqual(self.say("do I need an umbrella on wednesday"),
                         "Maybe. There's a forty percent chance of rain on Wednesday.")
        self.assertEqual(self.say("is it going to snow this weekend"),
                         "No snow is expected on Saturday. No snow is expected on Sunday.")
        self.assertEqual(self.say("will it snow on friday"), "Yes, there's snow expected on Friday.")
        self.assertEqual(self.say("is it raining"), "No, it's partly cloudy right now.")

    def test_temperature(self):
        self.assertEqual(self.say("how cold is it outside"),
                         "It's forty one degrees, but it feels like thirty four.")
        self.assertEqual(self.say("what's the high tomorrow"), "The high tomorrow is forty seven.")
        self.assertEqual(self.say("how cold will it be on friday"),
                         "The high on Friday is thirty three, and the low minus three.")

    def test_units_follow_the_settings(self):
        with patch.object(weather, "UNITS", "celsius"):
            self.say("weather in paris")
        self.assertEqual(self.api.units, "celsius")
        with patch.object(weather, "LOCATION", ""), patch.object(weather, "LATITUDE", "48.85"), \
                patch.object(weather, "LONGITUDE", "2.35"):
            self.assertTrue(self.say("weather").startswith("It's forty one"))  # no place named
            self.assertEqual(self.api.units, "celsius")

    def test_place_names_and_degrees(self):
        france = weather.Place(48.85, 2.35, "Paris", "Île-de-France", "France", "FR")
        springfield = weather.Place(39.8, -89.6, "Springfield", "Illinois", "United States", "us")
        tokyo = weather.Place(35.7, 139.7, "Tokyo", "Tokyo", "Japan", "JP")
        self.assertEqual(springfield.spoken(france), "Springfield, Illinois")
        self.assertEqual(tokyo.spoken(springfield), "Tokyo, Japan")
        self.assertEqual(france.spoken(france), "Paris, Île-de-France")
        self.assertEqual(weather._degrees(-0.8), "minus one degree")
        self.assertEqual(weather._degrees(1.2), "one degree")
        self.assertEqual(weather._degrees(0), "zero degrees")

    def test_not_set_up_or_offline(self):
        with patch.object(weather, "LOCATION", ""):
            self.assertEqual(self.say("what's the weather"), weather.NOT_SET_UP)
            self.assertTrue(self.say("what's the weather in paris").startswith("In Paris"))
        self.api.fail = True
        weather._geocoded.clear()
        with patch("builtins.print"):
            self.assertEqual(self.say("will it rain tomorrow"), weather.UNREACHABLE)

    def test_other_questions_are_not_weather(self):
        for text in ("what time is it", "what's the date", "how is it going",
                     "tell me about the weather in ancient rome and how it shaped history",
                     "play rain sounds"):
            with self.subTest(text=text):
                found = skills.handle(text)
                self.assertFalse(found and found[0].startswith("weather"), found)

    def test_help(self):
        reply = skills.handle("help with the weather")[1]
        self.assertIn("will it rain tomorrow", reply)
        for text in ("what's the weather", "what's the weather tomorrow",
                     "what's the weather on saturday", "what's the weather this weekend",
                     "will it rain tomorrow", "is it raining", "how cold is it outside",
                     "what's the weather in paris"):
            with self.subTest(text=text):
                self.assertTrue(skills.handle(text)[0].startswith("weather"))


if __name__ == "__main__":
    unittest.main()
