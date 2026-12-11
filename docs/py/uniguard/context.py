"""Rules that decide when a normally-suspicious character is legitimate text.

These rules are what keep the sanitizer from damaging real writing: ZWNJ in
Persian or Kurdish Sorani, ZWJ inside emoji sequences, variation selectors
after emoji or CJK ideographs, bidi marks in Hebrew/Arabic text, and so on.
"""

from __future__ import annotations

import unicodedata
from typing import Callable, Optional

from .scripts import (
    CJK_SCRIPTS, JOINING_SCRIPTS, NO_SPACE_SCRIPTS, RTL_SCRIPTS, script_of,
)

_EMOJI_POINTS = frozenset({
    0x00A9, 0x00AE, 0x203C, 0x2049, 0x2122, 0x2139, 0x2934, 0x2935,
    0x3030, 0x303D, 0x3297, 0x3299,
})


def is_emoji_like(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x1F000 <= cp <= 0x1FAFF
        or 0x2190 <= cp <= 0x21FF
        or 0x2300 <= cp <= 0x23FF
        or 0x25A0 <= cp <= 0x27BF
        or 0x2B00 <= cp <= 0x2BFF
        or cp in _EMOJI_POINTS
    )


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "M"


# Invisible "padding" an attacker can insert between any two characters (ZWSP, word
# joiner, mid-text BOM, soft hyphen, CGJ, invisible math operators, Mongolian vowel
# separator). Context rules look past these, so padding cannot strip the protection
# from genuine emoji sequences, Persian ZWNJ and similar.
_PADDING = frozenset({0x200B, 0x2060, 0xFEFF, 0x00AD, 0x034F, 0x2061, 0x2062, 0x2063, 0x2064, 0x180E})


def _is_padding(ch: str) -> bool:
    return ord(ch) in _PADDING


def _is_mark_or_padding(ch: str) -> bool:
    return ord(ch) in _PADDING or unicodedata.category(ch)[0] == "M"


def _is_emoji_modifier(ch: str) -> bool:
    cp = ord(ch)
    return cp in (0xFE0E, 0xFE0F) or 0x1F3FB <= cp <= 0x1F3FF or 0xE0020 <= cp <= 0xE007F


def _is_emoji_modifier_or_padding(ch: str) -> bool:
    return ord(ch) in _PADDING or _is_emoji_modifier(ch)


def _prev(text: str, i: int, skip: Callable[[str], bool]) -> Optional[str]:
    j = i - 1
    while j >= 0 and skip(text[j]):
        j -= 1
    return text[j] if j >= 0 else None


def _next(text: str, i: int, skip: Callable[[str], bool]) -> Optional[str]:
    j = i + 1
    while j < len(text) and skip(text[j]):
        j += 1
    return text[j] if j < len(text) else None


def _is_letter(ch: Optional[str]) -> bool:
    return ch is not None and unicodedata.category(ch)[0] == "L"


def _neighbor_in_script(text: str, i: int, scripts) -> bool:
    for ch in (_prev(text, i, _is_mark_or_padding), _next(text, i, _is_mark_or_padding)):
        if ch is not None and script_of(ch) in scripts:
            return True
    return False


class DocContext:
    """Per-document cache used to evaluate legitimacy rules."""

    def __init__(self, text: str):
        self.text = text
        self._has_rtl: Optional[bool] = None
        self._legit_tags: Optional[set] = None

    @property
    def has_rtl(self) -> bool:
        if self._has_rtl is None:
            self._has_rtl = any(script_of(c) in RTL_SCRIPTS for c in self.text)
        return self._has_rtl

    @property
    def legit_tags(self) -> set:
        """Positions of tag characters inside well-formed emoji tag sequences (e.g. subdivision flags)."""
        if self._legit_tags is None:
            legit = set()
            t = self.text
            i = 0
            while i < len(t):
                if t[i] == "\U0001F3F4":
                    j = i + 1
                    while j < len(t) and (0xE0020 <= ord(t[j]) <= 0xE007E or ord(t[j]) in _PADDING):
                        j += 1
                    if j > i + 1 and j < len(t) and ord(t[j]) == 0xE007F:
                        # only the tags are legitimate, not padding inserted between them
                        legit.update(k for k in range(i + 1, j + 1) if 0xE0020 <= ord(t[k]) <= 0xE007F)
                        i = j
                i += 1
            self._legit_tags = legit
        return self._legit_tags

    def is_legitimate(self, i: int, rule: Optional[str]) -> bool:
        if rule is None:
            return False
        fn = _RULES.get(rule)
        return bool(fn and fn(self, i))


def _joining(ctx: DocContext, i: int) -> bool:
    prev = _prev(ctx.text, i, _is_mark_or_padding)
    nxt = _next(ctx.text, i, _is_mark_or_padding)
    if not (_is_letter(prev) and _is_letter(nxt)):
        return False
    return script_of(prev) in JOINING_SCRIPTS or script_of(nxt) in JOINING_SCRIPTS


def _emoji_zwj(ctx: DocContext, i: int) -> bool:
    prev = _prev(ctx.text, i, _is_emoji_modifier_or_padding)
    nxt = _next(ctx.text, i, _is_padding)
    return prev is not None and nxt is not None and is_emoji_like(prev) and is_emoji_like(nxt)


def _joining_or_emoji(ctx: DocContext, i: int) -> bool:
    return _joining(ctx, i) or _emoji_zwj(ctx, i)


def _emoji_vs(ctx: DocContext, i: int) -> bool:
    prev = _prev(ctx.text, i, _is_padding)
    if prev is None:
        return False
    if is_emoji_like(prev):
        return True
    # keycap sequences: [0-9#*] U+FE0F U+20E3
    nxt = _next(ctx.text, i, _is_padding)
    return prev in "0123456789#*" and nxt is not None and nxt == "\u20e3"


def _standardized_variant(ctx: DocContext, i: int) -> bool:
    prev = _prev(ctx.text, i, _is_padding)
    return prev is not None and (script_of(prev) in ("Han", "Myanmar") or unicodedata.category(prev) == "Sm")


def _han_ivs(ctx: DocContext, i: int) -> bool:
    prev = _prev(ctx.text, i, _is_padding)
    return prev is not None and script_of(prev) == "Han"


def _neighbors(ctx: DocContext, i: int):
    return [c for c in (_prev(ctx.text, i, _is_padding), _next(ctx.text, i, _is_padding)) if c is not None]


def _in_braille(ctx: DocContext, i: int) -> bool:
    return any(0x2801 <= ord(c) <= 0x28FF for c in _neighbors(ctx, i))


def _cjk(ctx: DocContext, i: int) -> bool:
    return any(script_of(c) in CJK_SCRIPTS or 0x3000 <= ord(c) <= 0x303F or 0xFF00 <= ord(c) <= 0xFFEF
               for c in _neighbors(ctx, i))


_RULES = {
    "joining": _joining,
    "joining_or_emoji": _joining_or_emoji,
    "emoji": _emoji_vs,
    "rtl": lambda ctx, i: ctx.has_rtl,
    "no_space_script": lambda ctx, i: _neighbor_in_script(ctx.text, i, NO_SPACE_SCRIPTS),
    "bom_start": lambda ctx, i: i == 0,
    "khmer": lambda ctx, i: _neighbor_in_script(ctx.text, i, {"Khmer"}),
    "mongolian": lambda ctx, i: _neighbor_in_script(ctx.text, i, {"Mongolian"}),
    "hangul": lambda ctx, i: _neighbor_in_script(ctx.text, i, {"Hangul"}),
    "ogham": lambda ctx, i: _neighbor_in_script(ctx.text, i, {"Ogham"}),
    "braille": _in_braille,
    "cjk": _cjk,
    "standardized_variant": _standardized_variant,
    "han_ivs": _han_ivs,
    "emoji_tag": lambda ctx, i: i in ctx.legit_tags,
}
