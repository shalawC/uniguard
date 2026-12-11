"""Look-alike (confusable) character data.

A small built-in table covers the homoglyphs most often seen in practice
(Cyrillic, Greek and Armenian look-alikes of Latin letters, plus a few IPA
letters). For full coverage, download ``confusables.txt`` from the Unicode
security data (UTS #39) yourself and pass it to :func:`load_confusables`.
"""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from typing import List, Optional, Set, Tuple

from .scripts import COMMON, INHERITED, is_suspicious_mix, script_of, word_spans

_BUILTIN = {
    # Cyrillic lowercase
    "\u0430": "a", "\u0441": "c", "\u0501": "d", "\u0435": "e", "\u04bb": "h",
    "\u0456": "i", "\u0458": "j", "\u04cf": "l", "\u043e": "o", "\u0440": "p",
    "\u051b": "q", "\u0455": "s", "\u051d": "w", "\u0445": "x", "\u0443": "y",
    # Cyrillic uppercase
    "\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E", "\u041d": "H",
    "\u0406": "I", "\u0408": "J", "\u041a": "K", "\u041c": "M", "\u041e": "O",
    "\u0420": "P", "\u051a": "Q", "\u0405": "S", "\u0422": "T", "\u051c": "W",
    "\u0425": "X", "\u04ae": "Y", "\u04c0": "l",
    # Greek uppercase
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H",
    "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
    "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X",
    # Greek lowercase
    "\u03b1": "a", "\u03b9": "i", "\u03bd": "v", "\u03bf": "o", "\u03c1": "p",
    "\u03c5": "u", "\u03f2": "c", "\u03f3": "j",
    # Armenian
    "\u0585": "o", "\u057d": "u", "\u0570": "h", "\u0578": "n",
    # Latin letters that look like ASCII (same script)
    "\u0251": "a", "\u0261": "g", "\u0131": "i", "\u0237": "j", "\u0269": "i",
    "\u01c0": "l",
}


class Confusables:
    """Confusable mapping with lookups in both directions."""

    def __init__(self, table: Optional[dict] = None):
        self.table = dict(_BUILTIN if table is None else table)
        # (prototype char, script) -> a look-alike in that script
        self._reverse: dict = {}
        self._prototypes = set()
        for src, dst in self.table.items():
            if len(dst) == 1:
                self._reverse.setdefault((dst, script_of(src)), src)
                self._prototypes.add(dst)

    def prototype(self, ch: str) -> str:
        return self.table.get(ch, ch)

    def is_confusable(self, ch: str) -> bool:
        return ch in self.table or ch in self._prototypes

    def to_script(self, ch: str, target_script: str) -> Optional[str]:
        """Look-alike of ``ch`` written in ``target_script``, or ``None`` if there is none."""
        if script_of(ch) == target_script:
            return ch
        proto = self.prototype(ch)
        if len(proto) == 1 and script_of(proto) == target_script:
            return proto
        return self._reverse.get((proto, target_script))

    def skeleton(self, text: str) -> str:
        """UTS #39 skeleton: NFD, map every character to its prototype, NFD again."""
        mapped = "".join(self.prototype(c) for c in unicodedata.normalize("NFD", text))
        return unicodedata.normalize("NFD", mapped)


def load_confusables(path: str) -> Confusables:
    """Parse the official ``confusables.txt`` (format: ``src ; target ; type # comment``)."""
    table = {}
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(";")]
            if len(parts) < 2:
                continue
            src = "".join(chr(int(h, 16)) for h in parts[0].split())
            dst = "".join(chr(int(h, 16)) for h in parts[1].split())
            if len(src) == 1 and src != dst:
                table[src] = dst
    return Confusables(table)


DEFAULT = Confusables()


def homoglyph_folds(
    text: str,
    conf: Optional[Confusables] = None,
    min_letters: int = 3,
    min_confusable: float = 0.95,
) -> Tuple[str, Set[str], List[Tuple[int, str, str]]]:
    """Plan look-alike folding toward the document's base script.

    Returns ``(base, imitators, folds)``:

    * ``base``: the genuine script, i.e. the most frequent script whose letters
      are not confined to look-alikes of another script present. Latin uses t,
      n, m... which have no Cyrillic look-alike, so this holds even when an attack
      replaces most letters.
    * ``imitators``: scripts with attack evidence. At least ``min_letters`` of
      their letters sit inside words that also contain base letters, and nearly
      all of those have a base look-alike. Whole foreign words and standalone
      math symbols are not evidence.
    * ``folds``: ``(index, char, replacement)`` for every letter to fold. These
      are the non-base letters inside suspiciously mixed words containing base
      letters, plus (only when there is attack evidence) whole words made
      entirely of look-alikes, such as "a" or "TE" written in Cyrillic or Greek.
      Foreign words containing any letter with no look-alike are left alone,
      which protects genuine quotations even inside an attacked document.
    """
    conf = conf or DEFAULT
    words = []  # per word: [(index, char, script)]
    for start, end in word_spans(text):
        letters = []
        for k, c in enumerate(text[start:end]):
            if unicodedata.category(c)[0] != "L":
                continue
            s = script_of(c)
            if s not in (COMMON, INHERITED, "Math_Alphanumeric"):
                letters.append((start + k, c, s))
        if letters:
            words.append(letters)
    totals = Counter(s for w in words for _, _, s in w)
    if not totals:
        return COMMON, set(), []
    by_script = defaultdict(list)
    for w in words:
        for _, c, s in w:
            by_script[s].append(c)

    def confined(chars, target):
        return sum(1 for c in chars if conf.to_script(c, target)) >= min_confusable * len(chars)

    present = list(totals)
    free = [s for s in present if not any(confined(by_script[s], t) for t in present if t != s)]
    base = max(free or present, key=lambda s: totals[s])

    evidence = defaultdict(list)
    for w in words:
        if any(s == base for _, _, s in w):
            for _, c, s in w:
                if s != base:
                    evidence[s].append(c)
    imitators = {s for s, chars in evidence.items()
                 if len(chars) >= min_letters and confined(chars, base)}

    folds = []
    for w in words:
        scripts = {s for _, _, s in w}
        if scripts == {base}:
            continue
        if base in scripts:
            if not is_suspicious_mix(scripts):
                continue  # e.g. Han + Katakana in Japanese
            for i, c, s in w:
                if s != base:
                    look = conf.to_script(c, base)
                    if look and look != c:
                        folds.append((i, c, look))
            continue
        looks = [conf.to_script(c, base) for _, c, _ in w]
        if imitators and all(looks):
            folds.extend((i, c, look) for (i, c, _), look in zip(w, looks) if look != c)
        elif is_suspicious_mix(scripts):
            counts = Counter(s for _, _, s in w)
            top = max(counts.values())
            target = sorted(s for s, n in counts.items() if n == top)[0]
            for i, c, s in w:
                if s != target:
                    look = conf.to_script(c, target)
                    if look and look != c:
                        folds.append((i, c, look))
    return base, imitators, folds


def impersonating_scripts(text: str, conf: Optional[Confusables] = None,
                          min_letters: int = 3, min_confusable: float = 0.95) -> Tuple[str, Set[str]]:
    """``(base_script, imitators)`` from :func:`homoglyph_folds`."""
    base, imitators, _ = homoglyph_folds(text, conf, min_letters, min_confusable)
    return base, imitators
