"""Catalogue of Unicode characters that can hide information in plain text.

Each entry records:

* ``kind``     - a coarse class used in reports and per-rule statistics;
* ``severity`` - how suspicious the character is *outside* a legitimate context;
* ``context``  - the name of the rule (see :mod:`uniguard.context`) under which
  the character is normal text, or ``None`` if it is never expected in prose.

Characters not listed here are classified by general category in
:func:`classify` (other format characters, controls, private use, unassigned).
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Optional

SEVERITY_WEIGHT = {"low": 1, "medium": 3, "high": 10}


@dataclass(frozen=True)
class CharInfo:
    kind: str
    severity: str
    context: Optional[str] = None


SPECIAL: dict = {}


def _add(cps, kind, severity, context=None):
    for cp in cps:
        SPECIAL[cp] = CharInfo(kind, severity, context)


# --- Zero-width and other invisible format characters -----------------------
_add([0x00AD], "invisible", "low")                       # SOFT HYPHEN
_add([0x034F], "invisible", "medium")                    # COMBINING GRAPHEME JOINER
_add([0x17B4, 0x17B5], "invisible", "high", "khmer")     # KHMER VOWEL INHERENT AQ/AA
_add([0x180E], "invisible", "high", "mongolian")         # MONGOLIAN VOWEL SEPARATOR
_add([0x200B], "invisible", "high", "no_space_script")   # ZERO WIDTH SPACE
_add([0x200C], "invisible", "high", "joining")           # ZERO WIDTH NON-JOINER
_add([0x200D], "invisible", "high", "joining_or_emoji")  # ZERO WIDTH JOINER
_add([0x2060], "invisible", "high")                      # WORD JOINER
_add(range(0x2061, 0x2065), "invisible", "high")         # invisible math operators
_add(range(0x206A, 0x2070), "invisible", "high")         # deprecated format controls
_add([0xFEFF], "invisible", "high", "bom_start")         # ZWNBSP / byte order mark
_add(range(0xFFF9, 0xFFFC), "invisible", "high")         # interlinear annotation
_add(range(0x1BCA0, 0x1BCA4), "invisible", "high")       # shorthand format controls
_add(range(0x1D173, 0x1D17B), "invisible", "high")       # musical symbol format

# --- Bidirectional controls ("Trojan Source" class) -------------------------
_add([0x061C, 0x200E, 0x200F], "bidi", "medium", "rtl")  # ALM, LRM, RLM
_add(range(0x202A, 0x202F), "bidi", "high")              # LRE RLE PDF LRO RLO
_add(range(0x2066, 0x206A), "bidi", "high")              # LRI RLI FSI PDI

# --- Variation selectors -----------------------------------------------------
_add([0x180B, 0x180C, 0x180D, 0x180F], "variation_selector", "high", "mongolian")
_add(range(0xFE00, 0xFE0E), "variation_selector", "high", "standardized_variant")
_add([0xFE0E, 0xFE0F], "variation_selector", "high", "emoji")
_add(range(0xE0100, 0xE01F0), "variation_selector", "high", "han_ivs")

# --- Tag characters ----------------------------------------------------------
_add([0xE0001], "tag", "high")                           # LANGUAGE TAG (deprecated)
_add(range(0xE0020, 0xE0080), "tag", "high", "emoji_tag")

# --- Blank-looking letters and symbols ---------------------------------------
_add([0x115F, 0x1160, 0x3164, 0xFFA0], "filler", "high", "hangul")
_add([0x2800], "filler", "medium", "braille")            # BRAILLE PATTERN BLANK

# --- Space characters other than U+0020 --------------------------------------
_add([0x00A0, 0x202F], "space", "low")                   # NBSP, NARROW NBSP
_add([0x1680], "space", "medium", "ogham")               # OGHAM SPACE MARK
_add(range(0x2000, 0x200B), "space", "medium")           # EN QUAD .. HAIR SPACE
_add([0x205F], "space", "medium")                        # MEDIUM MATHEMATICAL SPACE
_add([0x3000], "space", "low", "cjk")                    # IDEOGRAPHIC SPACE
_add([0x2028, 0x2029], "space", "medium")                # LINE / PARAGRAPH SEPARATOR
_add([0x0085], "control", "low")                         # NEXT LINE


ALLOWED_CONTROLS = frozenset("\t\n\r")


def is_noncharacter(cp: int) -> bool:
    return 0xFDD0 <= cp <= 0xFDEF or (cp & 0xFFFE) == 0xFFFE


def classify(ch: str) -> Optional[CharInfo]:
    """Return :class:`CharInfo` for a suspicious character, or ``None`` if it is ordinary."""
    cp = ord(ch)
    info = SPECIAL.get(cp)
    if info is not None:
        return info
    if cp < 0x80:
        if ch in ALLOWED_CONTROLS or 0x20 <= cp < 0x7F:
            return None
        if ch in "\x0b\x0c":
            return CharInfo("control", "low")
        return CharInfo("control", "high")
    cat = unicodedata.category(ch)
    if cat == "Cf":
        return CharInfo("invisible", "medium")
    if cat == "Cc":
        return CharInfo("control", "high")
    if cat == "Cs":
        return CharInfo("control", "high")
    if cat == "Co":
        return CharInfo("private_use", "low")
    if cat == "Cn":
        if is_noncharacter(cp):
            return CharInfo("noncharacter", "high")
        # May simply be newer than this Python's Unicode database.
        return CharInfo("unassigned", "low")
    if cat == "Zs":  # any space not catalogued above
        return CharInfo("space", "medium")
    return None


def styled_letter_severity(ch: str) -> Optional[str]:
    """Severity for letters that NFKC folds to ASCII (math bold, fullwidth, circled...).

    Returns ``None`` for ordinary characters.
    """
    cp = ord(ch)
    if cp < 0x80:
        return None
    cat = unicodedata.category(ch)
    enclosed = 0x2460 <= cp <= 0x24FF or 0x1F100 <= cp <= 0x1F1FF
    if not (cat[0] == "L" or enclosed):
        return None
    folded = unicodedata.normalize("NFKC", ch)
    if folded == ch or not folded.isascii() or not folded.strip():
        return None
    if 0x1D400 <= cp <= 0x1D7FF or enclosed:
        return "medium"
    return "low"  # fullwidth forms, ligatures, superscript letters, letterlike symbols
