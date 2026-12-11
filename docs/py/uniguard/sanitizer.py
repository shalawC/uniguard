"""Sanitizer: remove or fold Unicode features that can hide information.

Three presets trade protection against damage to legitimate text:

* ``minimal``    - strip hidden characters outside legitimate contexts, replace
                   exotic spaces, drop stray control characters;
* ``standard``   - ``minimal`` + fold look-alike letters in mixed-script words + NFC;
* ``aggressive`` - ignore context rules, fold same-script look-alikes, NFKC,
                   replace every non-ASCII space, cap stacked combining marks,
                   drop private-use and unassigned code points.

Every edit is logged as a :class:`Change` with the rule that caused it, so the
damage a policy does to clean text can be broken down rule by rule.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import List, Optional, Union

from .charsets import classify
from .confusables import DEFAULT, Confusables, homoglyph_folds
from .context import DocContext
from .scanner import HIDDEN_KINDS, _words
from .scripts import COMMON, INHERITED, script_of


@dataclass(frozen=True)
class Policy:
    name: str
    strip_hidden: bool = True
    respect_context: bool = True
    spaces: str = "exotic"              # "none" | "exotic" | "all"
    controls: bool = True
    fold_mixed_script: bool = False
    fold_same_script: bool = False
    normalization: Optional[str] = None  # None | "NFC" | "NFKC"
    strip_private_use: bool = False
    strip_unassigned: bool = False
    max_combining: Optional[int] = None


POLICIES = {
    "minimal": Policy("minimal"),
    "standard": Policy("standard", fold_mixed_script=True, normalization="NFC"),
    "aggressive": Policy(
        "aggressive", respect_context=False, spaces="all", fold_mixed_script=True,
        fold_same_script=True, normalization="NFKC", strip_private_use=True,
        strip_unassigned=True, max_combining=4,
    ),
}

_KEEP_IN_EXOTIC = frozenset({0x00A0, 0x202F})  # NBSP and narrow NBSP are normal typography


@dataclass
class Change:
    index: int          # position in the text as it was at the start of this stage
    original: str
    replacement: str
    rule: str
    stage: str


@dataclass
class SanitizeResult:
    text: str
    policy: str
    changes: List[Change] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.changes)

    def rule_counts(self) -> Counter:
        """Characters affected per rule."""
        c: Counter = Counter()
        for ch in self.changes:
            c[ch.rule] += max(len(ch.original), len(ch.replacement), 1)
        return c


def _char_pass(text: str, p: Policy) -> tuple:
    ctx = DocContext(text)
    out: list = []
    changes: list = []
    for i, ch in enumerate(text):
        info = classify(ch)
        if info is None or (p.respect_context and ctx.is_legitimate(i, info.context)):
            out.append(ch)
            continue
        kind, repl, rule = info.kind, ch, None
        if kind in HIDDEN_KINDS or kind == "filler":
            if p.strip_hidden:
                repl, rule = (" " if ch == "\u2800" else ""), f"strip:{kind}"
        elif kind == "space":
            if ch in "\u2028\u2029":
                if p.spaces != "none":
                    repl, rule = "\n", "space"
            elif p.spaces == "all" or (p.spaces == "exotic" and ord(ch) not in _KEEP_IN_EXOTIC):
                repl, rule = " ", "space"
        elif kind == "control":
            if p.controls:
                repl, rule = ("\n" if ch in "\x0b\x0c\x85" else ""), "control"
        elif kind == "noncharacter":
            if p.controls:
                repl, rule = "", "strip:noncharacter"
        elif kind == "private_use":
            if p.strip_private_use:
                repl, rule = "", "strip:private_use"
        elif kind == "unassigned":
            if p.strip_unassigned:
                repl, rule = "", "strip:unassigned"
        if rule is not None and repl != ch:
            changes.append(Change(i, ch, repl, rule, "chars"))
        out.append(repl)
    return "".join(out), changes


def _fold_pass(text: str, p: Policy, conf: Confusables) -> tuple:
    changes: list = []
    if p.fold_mixed_script:
        # Fold look-alikes toward the document's base script (see homoglyph_folds),
        # including whole words an attack replaced, but never genuine foreign words.
        _, imitators, folds = homoglyph_folds(text, conf)
        if folds:
            rule = "fold:homoglyph" if imitators else "fold:mixed_script"
            chars = list(text)
            for i, c, look in folds:
                chars[i] = look
                changes.append(Change(i, c, look, rule, "fold"))
            text = "".join(chars)
    if not p.fold_same_script:
        return text, changes
    chars = list(text)
    for start, end in _words(text):
        word = text[start:end]
        scripts = {script_of(c) for c in word} - {COMMON, INHERITED, "Math_Alphanumeric"}
        if scripts == {"Latin"}:
            for k, c in enumerate(word):
                if ord(c) < 0x80 or unicodedata.category(c)[0] != "L":
                    continue
                proto = conf.prototype(c)
                others = [x for x in word if x != c and unicodedata.category(x)[0] == "L"]
                if proto != c and proto.isascii() and all(ord(x) < 0x80 for x in others):
                    chars[start + k] = proto
                    changes.append(Change(start + k, c, proto, "fold:same_script", "fold"))
    return "".join(chars), changes


def _cap_combining(text: str, limit: int) -> tuple:
    out: list = []
    changes: list = []
    run = 0
    for i, ch in enumerate(text):
        if unicodedata.category(ch)[0] == "M":
            run += 1
            if run > limit:
                changes.append(Change(i, ch, "", "cap:combining", "combining"))
                continue
        else:
            run = 0
        out.append(ch)
    return "".join(out), changes


_NON_ASCII = re.compile(r"[^\x00-\x7f]+")


def _normalize(text: str, form: str) -> tuple:
    """Normalize while logging each changed span.

    ASCII is stable under NFC/NFKC and no ASCII character is the second element
    of a composition, so each non-ASCII run plus the one ASCII character before
    it (which may compose with following marks) normalizes independently.
    """
    if unicodedata.is_normalized(form, text):
        return text, []
    out: list = []
    changes: list = []
    last = 0
    rule = f"normalize:{form}"
    for m in _NON_ASCII.finditer(text):
        cs = max(m.start() - 1, last)
        out.append(text[last:cs])
        chunk = text[cs:m.end()]
        norm = unicodedata.normalize(form, chunk)
        if norm != chunk:
            pre = 0
            while pre < min(len(chunk), len(norm)) and chunk[pre] == norm[pre]:
                pre += 1
            suf = 0
            while (suf < len(chunk) - pre and suf < len(norm) - pre
                   and chunk[-1 - suf] == norm[-1 - suf]):
                suf += 1
            changes.append(Change(cs + pre, chunk[pre:len(chunk) - suf],
                                  norm[pre:len(norm) - suf], rule, "normalize"))
        out.append(norm)
        last = m.end()
    out.append(text[last:])
    return "".join(out), changes


def sanitize(
    text: str,
    policy: Union[str, Policy] = "standard",
    confusables: Confusables = DEFAULT,
) -> SanitizeResult:
    """Sanitize ``text`` with a preset name or a custom :class:`Policy`."""
    p = POLICIES[policy] if isinstance(policy, str) else policy
    changes: list = []
    text, c = _char_pass(text, p)
    changes += c
    if p.fold_mixed_script or p.fold_same_script:
        text, c = _fold_pass(text, p, confusables)
        changes += c
    if p.max_combining is not None:
        text, c = _cap_combining(text, p.max_combining)
        changes += c
    if p.normalization:
        text, c = _normalize(text, p.normalization)
        changes += c
    return SanitizeResult(text, p.name, changes)


def custom_policy(base: str = "standard", **overrides) -> Policy:
    """A preset with some fields changed, e.g. ``custom_policy("standard", normalization="NFKC")``."""
    return replace(POLICIES[base], name=overrides.pop("name", f"{base}+custom"), **overrides)
