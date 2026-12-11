"""Scanner: find and score Unicode features that can hide information in text.

The scanner never changes text. It reports *where* suspicious characters are,
*what* they are, and a severity-weighted risk score, so it can be used both as
a forensic report and as a manipulation detector (risk score as the signal).
"""

from __future__ import annotations

import unicodedata
from dataclasses import asdict, dataclass, field
from typing import List, Optional

from .charsets import SEVERITY_WEIGHT, classify, styled_letter_severity
from .confusables import DEFAULT, Confusables, homoglyph_folds
from .context import DocContext, _is_mark_or_padding, _next, _prev
from .scripts import COMMON, INHERITED, is_suspicious_mix, script_of
from .scripts import word_spans as _words

HIDDEN_KINDS = frozenset({"invisible", "bidi", "variation_selector", "tag", "filler"})
_SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2}
RULE_SETS = ("v1", "v2")
_ZWNJ = "\u200c"


def _boundary_zwnj(text: str, i: int) -> bool:
    """v2: a ZWNJ with an Arabic-script letter on one side and no letter on the other.

    Such a ZWNJ sits at a word boundary (before a space or punctuation, after a
    digit, at the edge of the text), where it cannot change how the text renders.
    The other side must be a space, punctuation, a digit or the text edge; another
    format character (for example a second ZWNJ) keeps the default severity.
    """
    sides =(_prev(text, i, _is_mark_or_padding), _next(text, i, _is_mark_or_padding))

    def arabic_letter(ch):
        return ch is not None and unicodedata.category(ch)[0] == "L" and script_of(ch) == "Arabic"

    def boundary(ch):
        return ch is None or unicodedata.category(ch)[0] in ("Z", "P", "N")

    return (arabic_letter(sides[0]) and boundary(sides[1])) or (boundary(sides[0]) and arabic_letter(sides[1]))


@dataclass
class Finding:
    index: int
    length: int
    kind: str
    severity: str
    codepoints: List[str]
    detail: str = ""


@dataclass
class ScanReport:
    length: int
    findings: List[Finding] = field(default_factory=list)
    counts: dict = field(default_factory=dict)        # kind -> flagged characters
    legit_counts: dict = field(default_factory=dict)  # kind -> characters accepted by a context rule
    risk: float = 0.0                                 # weighted flagged characters per 1,000 chars
    max_severity: Optional[str] = None

    @property
    def suspicious(self) -> bool:
        return self.max_severity in ("medium", "high")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["suspicious"] = self.suspicious
        return d


def _cp(ch: str) -> str:
    return f"U+{ord(ch):04X}"


def _name(ch: str) -> str:
    return unicodedata.name(ch, _cp(ch))


class _Builder:
    def __init__(self, n: int):
        self.report = ScanReport(length=n)
        self.weight = 0.0

    def add(self, index, length, kind, severity, chars, detail=""):
        cps = sorted({_cp(c) for c in chars})[:8]
        self.report.findings.append(Finding(index, length, kind, severity, cps, detail))
        self.report.counts[kind] = self.report.counts.get(kind, 0) + length
        self.weight += SEVERITY_WEIGHT[severity] * length
        cur = self.report.max_severity
        if cur is None or _SEVERITY_ORDER[severity] > _SEVERITY_ORDER[cur]:
            self.report.max_severity = severity

    def legit(self, kind):
        self.report.legit_counts[kind] = self.report.legit_counts.get(kind, 0) + 1


def scan(
    text: str,
    confusables: Confusables = DEFAULT,
    max_combining: int = 4,
    run_threshold: int = 3,
    rules: str = "v1",
) -> ScanReport:
    """Scan ``text`` and return a :class:`ScanReport`.

    ``max_combining``  - longest run of combining marks treated as normal.
    ``run_threshold``  - consecutive hidden characters reported as a ``hidden_run``.
    ``rules``          - ``"v1"`` (default, the rules evaluated in the paper's main
                         results) or ``"v2"``, which reports two visible-only cases
                         at low severity: a ZWNJ at an Arabic-script word boundary,
                         and a Latin letter inside an Arabic-script word that has no
                         Arabic-script look-alike. Neither changes how text renders
                         or imitates another letter; the sanitizer is unchanged.
    """
    if rules not in RULE_SETS:
        raise ValueError(f"rules must be one of {RULE_SETS}, got {rules!r}")
    v2 = rules == "v2"
    b = _Builder(len(text))
    ctx = DocContext(text)

    # 1. character-level pass (adjacent flags of the same kind are merged)
    pending: Optional[list] = None  # [start, kind, severity, chars]
    hidden_run_start = None
    mark_run_start = None

    def flush():
        nonlocal pending
        if pending is not None:
            start, kind, sev, chars = pending
            b.add(start, len(chars), kind, sev, chars, _name(chars[0]) if len(set(chars)) == 1 else "")
            pending = None

    def close_hidden_run(end):
        nonlocal hidden_run_start
        if hidden_run_start is not None and end - hidden_run_start >= run_threshold:
            n = end - hidden_run_start
            b.add(hidden_run_start, n, "hidden_run", "high", text[hidden_run_start:end],
                  f"{n} consecutive hidden characters")
        hidden_run_start = None

    for i, ch in enumerate(text):
        flagged_kind = None
        info = classify(ch)
        if info is not None:
            if ctx.is_legitimate(i, info.context):
                b.legit(info.kind)
            else:
                flagged_kind = info.kind
                severity = info.severity
                if v2 and ch == _ZWNJ and _boundary_zwnj(text, i):
                    severity = "low"
                if pending is not None and pending[1] == info.kind and pending[0] + len(pending[3]) == i:
                    pending[3].append(ch)
                    if _SEVERITY_ORDER[severity] > _SEVERITY_ORDER[pending[2]]:
                        pending[2] = severity
                else:
                    flush()
                    pending = [i, info.kind, severity, [ch]]
        else:
            sev = styled_letter_severity(ch)
            if sev is not None:
                flush()
                b.add(i, 1, "styled_letter", sev, ch,
                      f"{_name(ch)} -> {unicodedata.normalize('NFKC', ch)!r}")
        if flagged_kind is None:
            flush()

        if flagged_kind in HIDDEN_KINDS:
            if hidden_run_start is None:
                hidden_run_start = i
        else:
            close_hidden_run(i)

        is_mark = unicodedata.category(ch)[0] == "M"
        if is_mark and flagged_kind is None:
            if mark_run_start is None:
                mark_run_start = i
        else:
            if mark_run_start is not None and i - mark_run_start > max_combining:
                b.add(mark_run_start, i - mark_run_start, "combining_stack", "medium",
                      text[mark_run_start:i], f"{i - mark_run_start} stacked combining marks")
            mark_run_start = None
    flush()
    close_hidden_run(len(text))
    if mark_run_start is not None and len(text) - mark_run_start > max_combining:
        n = len(text) - mark_run_start
        b.add(mark_run_start, n, "combining_stack", "medium", text[mark_run_start:], f"{n} stacked combining marks")

    # 2. look-alike letters, planned for folding toward the document's base script.
    #    With attack evidence they are "homoglyph"; a stray one is "mixed_script".
    base, imitators, folds = homoglyph_folds(text, confusables)
    kind = "homoglyph" if imitators else "mixed_script"
    folded = set()
    for i, c, look in folds:
        folded.add(i)
        b.add(i, 1, kind, "high", c, f"{_name(c)} imitating {base} {look!r}")

    # 3. word-level pass: mixed-script letters with no look-alike, same-script look-alikes
    for start, end in _words(text):
        word = text[start:end]
        counts: dict = {}
        for c in word:
            s = script_of(c)
            if s not in (COMMON, INHERITED, "Math_Alphanumeric"):
                counts[s] = counts.get(s, 0) + 1
        if is_suspicious_mix(set(counts)):
            top = max(counts.values())
            target = base if base in counts else sorted(s for s, n in counts.items() if n == top)[0]
            for k, c in enumerate(word):
                s = script_of(c)
                if start + k in folded or s in (COMMON, INHERITED, "Math_Alphanumeric", target):
                    continue
                sev = "medium"
                if v2 and target == "Arabic" and s == "Latin" and confusables.to_script(c, "Arabic") is None:
                    sev = "low"  # visibly foreign: it cannot pass for an Arabic-script letter
                b.add(start + k, 1, "mixed_script", sev, c, f"{_name(c)} in a {target} word")
        elif set(counts) == {"Latin"}:
            for k, c in enumerate(word):
                if ord(c) < 0x80 or unicodedata.category(c)[0] != "L":
                    continue
                proto = confusables.prototype(c)
                if proto != c and proto.isascii():
                    others = [x for x in word if x != c and unicodedata.category(x)[0] == "L"]
                    if all(ord(x) < 0x80 for x in others):
                        b.add(start + k, 1, "same_script_confusable", "low", c,
                              f"{_name(c)} looks like {proto!r}")

    b.report.findings.sort(key=lambda f: (f.index, f.kind))
    b.report.risk = round(1000.0 * b.weight / max(len(text), 1), 3)
    return b.report
