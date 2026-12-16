"""Spoken-English helpers shared by the skills: numbers, counts, lists, durations.

The speech models read words more reliably than digits, so replies spell
numbers out. This module imports no other app module, so anything may use it.
"""
import re

_SMALL = {word: value for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {word: (index + 2) * 10 for index, word in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())}


def words(number: int) -> str:
    """0-999 in words: 125 -> "one hundred twenty five" (1000 says "ten hundred")."""
    if number < 20:
        return list(_SMALL)[number]
    if number < 100:
        tens, ones = divmod(number, 10)
        word = list(_TENS)[tens - 2]
        return word if not ones else f"{word} {list(_SMALL)[ones]}"
    hundreds, rest = divmod(number, 100)
    word = f"{words(hundreds)} hundred"
    return word if not rest else f"{word} {words(rest)}"


def big_words(number: int) -> str:
    """Like words(), but says thousands: 12400 -> "twelve thousand four hundred"."""
    thousands, rest = divmod(int(number), 1000)
    if not thousands:
        return words(rest)
    return f"{words(thousands)} thousand" + (f" {words(rest)}" if rest else "")


def digits(text: str) -> str:
    """Rewrite number words as digits: "twenty five" -> "25"."""
    tens = "|".join(_TENS)
    small = "|".join(sorted(_SMALL, key=len, reverse=True))
    text = re.sub(rf"\b({tens}) ({'|'.join(list(_SMALL)[1:10])})\b",
                  lambda m: str(_TENS[m.group(1)] + _SMALL[m.group(2)]), text)
    text = re.sub(rf"\b({tens})\b", lambda m: str(_TENS[m.group(1)]), text)
    return re.sub(rf"\b({small})\b", lambda m: str(_SMALL[m.group(1)]), text)


def count(number: int, noun: str) -> str:
    """"one timer", "three timers": the noun gets a plain "s" unless the number is 1."""
    return f"{words(number)} {noun}{'' if number == 1 else 's'}"


def join_list(items, serial: bool = False) -> str:
    """"a, b and c". With serial=True: "a, b, and c" (and "a, and b" for two)."""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + (", and " if serial else " and ") + items[-1]


def say_duration(seconds: float) -> str:
    """Durations in words, which the speech models read reliably."""
    seconds = max(1, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return join_list([count(value, unit)
                      for value, unit in ((hours, "hour"), (minutes, "minute"), (secs, "second")) if value])
