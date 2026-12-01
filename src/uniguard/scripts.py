"""Approximate Unicode script lookup for letters, using block ranges.

The Python standard library does not expose the Unicode ``Script`` property,
so this module maps letters to scripts with a compact range table. It is only
consulted for letters (general category ``L*``); marks are ``Inherited`` and
everything else (digits, punctuation, symbols, spaces) is ``Common``.

The table is accurate for the scripts that matter for homoglyph analysis
(Latin, Greek, Cyrillic, Armenian, Cherokee, Arabic-script, Indic, CJK).
For publication-grade results you can cross-check against the official
``Scripts.txt`` from the Unicode Character Database.
"""

from __future__ import annotations

import unicodedata
from bisect import bisect_right

_RANGES = [
    (0x0041, 0x005A, "Latin"), (0x0061, 0x007A, "Latin"),
    (0x00AA, 0x00AA, "Latin"), (0x00BA, 0x00BA, "Latin"),
    (0x00C0, 0x024F, "Latin"),
    (0x0250, 0x02AF, "Latin"),  # IPA Extensions
    (0x0370, 0x03E1, "Greek"), (0x03E2, 0x03EF, "Coptic"), (0x03F0, 0x03FF, "Greek"),
    (0x0400, 0x052F, "Cyrillic"),
    (0x0531, 0x058F, "Armenian"),
    (0x0591, 0x05FF, "Hebrew"),
    (0x0600, 0x06FF, "Arabic"),
    (0x0700, 0x074F, "Syriac"),
    (0x0750, 0x077F, "Arabic"),
    (0x0780, 0x07BF, "Thaana"),
    (0x07C0, 0x07FF, "Nko"),
    (0x0800, 0x083F, "Samaritan"),
    (0x0840, 0x085F, "Mandaic"),
    (0x0860, 0x086F, "Syriac"),
    (0x0870, 0x08FF, "Arabic"),
    (0x0900, 0x097F, "Devanagari"),
    (0x0980, 0x09FF, "Bengali"),
    (0x0A00, 0x0A7F, "Gurmukhi"),
    (0x0A80, 0x0AFF, "Gujarati"),
    (0x0B00, 0x0B7F, "Oriya"),
    (0x0B80, 0x0BFF, "Tamil"),
    (0x0C00, 0x0C7F, "Telugu"),
    (0x0C80, 0x0CFF, "Kannada"),
    (0x0D00, 0x0D7F, "Malayalam"),
    (0x0D80, 0x0DFF, "Sinhala"),
    (0x0E00, 0x0E7F, "Thai"),
    (0x0E80, 0x0EFF, "Lao"),
    (0x0F00, 0x0FFF, "Tibetan"),
    (0x1000, 0x109F, "Myanmar"),
    (0x10A0, 0x10FF, "Georgian"),
    (0x1100, 0x11FF, "Hangul"),
    (0x1200, 0x139F, "Ethiopic"),
    (0x13A0, 0x13FF, "Cherokee"),
    (0x1400, 0x167F, "Canadian_Aboriginal"),
    (0x1680, 0x169F, "Ogham"),
    (0x16A0, 0x16FF, "Runic"),
    (0x1780, 0x17FF, "Khmer"),
    (0x1800, 0x18AF, "Mongolian"),
    (0x18B0, 0x18FF, "Canadian_Aboriginal"),
    (0x19E0, 0x19FF, "Khmer"),
    (0x1A00, 0x1A1F, "Buginese"),
    (0x1B00, 0x1B7F, "Balinese"),
    (0x1C80, 0x1C8F, "Cyrillic"),
    (0x1C90, 0x1CBF, "Georgian"),
    (0x1D00, 0x1D25, "Latin"),  # Phonetic Extensions
    (0x1D26, 0x1D2A, "Greek"),
    (0x1D2B, 0x1D2B, "Cyrillic"),
    (0x1D2C, 0x1D5C, "Latin"),
    (0x1D5D, 0x1D61, "Greek"),
    (0x1D62, 0x1D65, "Latin"),
    (0x1D66, 0x1D6A, "Greek"),
    (0x1D6B, 0x1D77, "Latin"),
    (0x1D78, 0x1D78, "Cyrillic"),
    (0x1D79, 0x1DBE, "Latin"),
    (0x1DBF, 0x1DBF, "Greek"),
    (0x1E00, 0x1EFF, "Latin"),
    (0x1F00, 0x1FFF, "Greek"),
    (0x2071, 0x2071, "Latin"), (0x207F, 0x207F, "Latin"), (0x2090, 0x209C, "Latin"),
    (0x2C00, 0x2C5F, "Glagolitic"),
    (0x2C60, 0x2C7F, "Latin"),
    (0x2C80, 0x2CFF, "Coptic"),
    (0x2D00, 0x2D2F, "Georgian"),
    (0x2D30, 0x2D7F, "Tifinagh"),
    (0x2D80, 0x2DDF, "Ethiopic"),
    (0x2DE0, 0x2DFF, "Cyrillic"),
    (0x2E80, 0x2FDF, "Han"),
    (0x3005, 0x3005, "Han"), (0x3007, 0x3007, "Han"),
    (0x3021, 0x3029, "Han"), (0x3038, 0x303B, "Han"),
    (0x3041, 0x309F, "Hiragana"),
    (0x30A0, 0x30FF, "Katakana"),
    (0x3105, 0x312F, "Bopomofo"),
    (0x3131, 0x318F, "Hangul"),
    (0x31A0, 0x31BF, "Bopomofo"),
    (0x31F0, 0x31FF, "Katakana"),
    (0x3400, 0x4DBF, "Han"),
    (0x4E00, 0x9FFF, "Han"),
    (0xA000, 0xA4CF, "Yi"),
    (0xA4D0, 0xA4FF, "Lisu"),
    (0xA640, 0xA69F, "Cyrillic"),
    (0xA720, 0xA7FF, "Latin"),
    (0xA960, 0xA97F, "Hangul"),
    (0xAB30, 0xAB64, "Latin"),
    (0xAB65, 0xAB65, "Greek"),
    (0xAB66, 0xAB6F, "Latin"),
    (0xAB70, 0xABBF, "Cherokee"),
    (0xAC00, 0xD7FF, "Hangul"),
    (0xF900, 0xFAFF, "Han"),
    (0xFB00, 0xFB06, "Latin"),
    (0xFB13, 0xFB17, "Armenian"),
    (0xFB1D, 0xFB4F, "Hebrew"),
    (0xFB50, 0xFDFF, "Arabic"),
    (0xFE70, 0xFEFE, "Arabic"),
    (0xFF21, 0xFF3A, "Latin"), (0xFF41, 0xFF5A, "Latin"),
    (0xFF66, 0xFF6F, "Katakana"), (0xFF71, 0xFF9D, "Katakana"),
    (0xFFA0, 0xFFDC, "Hangul"),
    (0x10300, 0x1032F, "Old_Italic"),
    (0x10330, 0x1034F, "Gothic"),
    (0x10400, 0x1044F, "Deseret"),
    (0x1D400, 0x1D7FF, "Math_Alphanumeric"),  # NFKC folds these to Latin/Greek/digits
    (0x1E900, 0x1E95F, "Adlam"),
    (0x20000, 0x323AF, "Han"),
]
_RANGES.sort()
_STARTS = [r[0] for r in _RANGES]
_ENDS = [r[1] for r in _RANGES]
_NAMES = [r[2] for r in _RANGES]

COMMON = "Common"
INHERITED = "Inherited"

# Scripts where ZWNJ / ZWJ legitimately control joining or conjunct formation
# (Persian, Kurdish Sorani, Urdu, Hindi, Bengali, ...).
JOINING_SCRIPTS = frozenset({
    "Arabic", "Syriac", "Nko", "Mandaic", "Mongolian", "Adlam",
    "Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya", "Tamil",
    "Telugu", "Kannada", "Malayalam", "Sinhala", "Myanmar", "Khmer",
    "Tibetan", "Balinese",
})

RTL_SCRIPTS = frozenset({
    "Hebrew", "Arabic", "Syriac", "Thaana", "Nko", "Samaritan", "Mandaic", "Adlam",
})

# Scripts written without spaces, where ZWSP is a legitimate word-break hint.
NO_SPACE_SCRIPTS = frozenset({"Thai", "Lao", "Khmer", "Myanmar", "Tibetan"})

CJK_SCRIPTS = frozenset({"Han", "Hiragana", "Katakana", "Bopomofo", "Hangul"})

# Script mixes that are normal inside one word (UTS #39 "highly restrictive").
ALLOWED_MIXES = (
    frozenset({"Latin", "Han", "Hiragana", "Katakana"}),
    frozenset({"Latin", "Han", "Bopomofo"}),
    frozenset({"Latin", "Han", "Hangul"}),
)


_WORD_JOINERS = frozenset("\u200c\u200d")


def word_spans(text: str):
    """(start, end) spans of word-like runs: letters, marks, digits, and ZWNJ/ZWJ inside them."""
    start = None
    for i, ch in enumerate(text):
        cat = unicodedata.category(ch)
        inside = cat[0] in "LM" or cat == "Nd" or (ch in _WORD_JOINERS and start is not None)
        if inside:
            if start is None:
                start = i
        elif start is not None:
            yield start, i
            start = None
    if start is not None:
        yield start, len(text)


def script_of(ch: str) -> str:
    """Return the (approximate) script of a single character."""
    cat = unicodedata.category(ch)
    if cat[0] == "M":
        return INHERITED
    if cat[0] != "L":
        return COMMON
    cp = ord(ch)
    i = bisect_right(_STARTS, cp) - 1
    if i >= 0 and cp <= _ENDS[i]:
        return _NAMES[i]
    if cat == "Lm":  # modifier letters such as U+02BC are mostly script-neutral
        return COMMON
    return "Other"


def letter_scripts(text: str) -> set:
    """Set of real scripts (excluding Common/Inherited) used by letters in ``text``."""
    out = set()
    for ch in text:
        s = script_of(ch)
        if s not in (COMMON, INHERITED):
            out.add(s)
    return out


def is_suspicious_mix(scripts: set) -> bool:
    """True when a single word mixes scripts in a way natural text does not."""
    real = set(scripts) - {COMMON, INHERITED}
    if len(real) <= 1:
        return False
    return not any(real <= allowed for allowed in ALLOWED_MIXES)


def dominant_script(text: str) -> str:
    """Most frequent letter script in ``text`` (``Common`` if there are no letters)."""
    counts: dict = {}
    for ch in text:
        s = script_of(ch)
        if s not in (COMMON, INHERITED):
            counts[s] = counts.get(s, 0) + 1
    if not counts:
        return COMMON
    return max(counts.items(), key=lambda kv: kv[1])[0]
