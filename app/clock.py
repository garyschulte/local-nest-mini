"""Time and date by voice, answered locally without the language model.

    what time is it / what's the time / do you have the time
    what's the date / what day is it / what's today's date
    what year is it / what month is it

The clock is the container's local time: the host's /etc/localtime (mounted by
compose.jetson.yml), or TZ in .env, e.g. TZ=America/Los_Angeles. Answers are
spelled out in words, which the speech models read reliably.
"""

from datetime import datetime

from . import skills, speech

_ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth",
             7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh",
             12: "twelfth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth",
             16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth",
             20: "twentieth", 30: "thirtieth"}


def now():
    return datetime.now().astimezone()


def ordinal(day: int) -> str:
    if day in _ORDINALS:
        return _ORDINALS[day]
    tens, ones = divmod(day, 10)
    return f"{speech.words(tens * 10)} {_ORDINALS[ones]}"


def say_year(year: int) -> str:
    if 2000 <= year < 2010:
        return "two thousand" + (f" {speech.words(year - 2000)}" if year > 2000 else "")
    high, low = divmod(year, 100)
    return f"{speech.words(high)} {speech.words(low) if low >= 10 else f'oh {speech.words(low)}' if low else 'hundred'}"


def say_time(moment) -> str:
    hour, minute = moment.hour, moment.minute
    if minute == 0 and hour == 0:
        return "midnight"
    if minute == 0 and hour == 12:
        return "twelve noon"
    clock = speech.words(hour % 12 or 12)
    if minute == 0:
        clock += " o'clock"
    elif minute < 10:
        clock += f" oh {speech.words(minute)}"
    else:
        clock += f" {speech.words(minute)}"
    if hour < 12:
        part = "in the morning"
    elif hour < 18:
        part = "in the afternoon"
    else:
        part = "in the evening" if hour < 22 else "at night"
    return f"{clock} {part}"


def say_date(moment) -> str:
    return f"{moment:%A}, {moment:%B} {ordinal(moment.day)}"


_TIME = (r"what('s| is) the (current )?time( now| right now)?"
         r"|what time is it( now| right now)?"
         r"|(do you (have|know) )?(what )?the time"
         r"|tell me (what )?the time( is)?"
         r"|time( please| now)?|current time")
_DATE = (r"what('s| is) (the date|today's date|the date today|today)( today)?"
         r"|what day is (it|today)( today)?|what day of the week is it( today)?"
         r"|(tell me )?today's date|what date is (it|today)")


@skills.skill("time", _TIME, log=False, priority=skills.INFO)
def _time(match, text):
    return f"It's {say_time(now())}."


@skills.skill("date", _DATE, log=False, priority=skills.INFO)
def _date(match, text):
    return f"Today is {say_date(now())}."


@skills.skill("year", r"what year is it( now)?|what('s| is) the (current )?year", log=False,
              priority=skills.INFO)
def _year(match, text):
    return f"It's {say_year(now().year)}."


@skills.skill("month", r"what month is it( now)?|what('s| is) the (current )?month", log=False,
              priority=skills.INFO)
def _month(match, text):
    return f"It's {now():%B}."
