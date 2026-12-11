"""What the web interface shows for one text: the scan, a character map and all three policies.

Pure standard library, so the same code runs behind the local server (:mod:`uniguard.web`)
and inside the browser on the public demo page (Pyodide).
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from typing import Dict, List, Optional

from . import __version__
from .charsets import classify
from .confusables import DEFAULT, Confusables
from .sanitizer import POLICIES, sanitize
from .scanner import HIDDEN_KINDS, RULE_SETS, scan

MAX_GROUPS = 60  # distinct (rule, from, to) edits listed per policy; the rule counts stay complete

# Characters drawn as a labelled badge, because they show nothing (or only space) on screen.
_BADGE_KINDS = HIDDEN_KINDS | {"filler", "space", "control", "noncharacter", "private_use", "unassigned"}
_BADGE_CATEGORIES = {"Cc", "Cf", "Cn", "Co", "Cs", "Zl", "Zp", "Zs"}
_SHORT = {
    0x00A0: "NBSP", 0x00AD: "SHY", 0x034F: "CGJ", 0x061C: "ALM", 0x115F: "HF", 0x1160: "HF",
    0x180E: "MVS", 0x200B: "ZWSP", 0x200C: "ZWNJ", 0x200D: "ZWJ", 0x200E: "LRM", 0x200F: "RLM",
    0x2028: "LS", 0x2029: "PS", 0x202A: "LRE", 0x202B: "RLE", 0x202C: "PDF", 0x202D: "LRO",
    0x202E: "RLO", 0x202F: "NNBSP", 0x205F: "MMSP", 0x2060: "WJ", 0x2061: "FA", 0x2062: "IT",
    0x2063: "IS", 0x2064: "IP", 0x2066: "LRI", 0x2067: "RLI", 0x2068: "FSI", 0x2069: "PDI",
    0x2800: "BLANK", 0x3000: "IDSP", 0x3164: "HF", 0xFEFF: "BOM", 0xFFA0: "HF",
}


def _label(ch: str) -> str:
    """A short name for a character that has no visible shape."""
    cp = ord(ch)
    if cp in _SHORT:
        return _SHORT[cp]
    if 0xFE00 <= cp <= 0xFE0F:
        return f"VS{cp - 0xFE00 + 1}"
    if 0xE0100 <= cp <= 0xE01EF:
        return f"VS{cp - 0xE0100 + 17}"
    if 0xE0020 <= cp <= 0xE007E:
        return f"TAG {chr(cp - 0xE0000)}"
    if 0xE0000 <= cp <= 0xE007F:
        return "TAG"
    if 0x2000 <= cp <= 0x200A:
        return "SP"
    if cp < 0x20:
        return "^" + chr(cp + 0x40)
    return f"U+{cp:04X}"


def _char_piece(ch: str, finding_ids: Optional[List[int]], kept_kind: Optional[str]) -> dict:
    info = classify(ch)
    badge = (info is not None and info.kind in _BADGE_KINDS) or unicodedata.category(ch) in _BADGE_CATEGORIES
    piece = {"c": ch, "cp": f"U+{ord(ch):04X}", "name": unicodedata.name(ch, "unnamed character"),
             "badge": badge}
    if badge:
        piece["label"] = _label(ch)
    if finding_ids:
        piece["f"] = finding_ids
    else:
        piece["kept"] = kept_kind
    return piece


def _describe(s: str) -> str:
    if not s:
        return ""
    names = [f"U+{ord(c):04X} {unicodedata.name(c, '')}".strip() for c in s[:3]]
    return ", ".join(names) + (", ..." if len(s) > 3 else "")


def _policy_result(text: str, policy: str, confusables: Confusables) -> dict:
    res = sanitize(text, policy, confusables)
    groups = Counter((c.rule, c.original, c.replacement) for c in res.changes)
    edits = [{"rule": rule, "from": a, "to": b, "count": n, "from_desc": _describe(a), "to_desc": _describe(b)}
             for (rule, a, b), n in groups.most_common(MAX_GROUPS)]
    return {"text": res.text, "changes": len(res.changes), "by_rule": dict(res.rule_counts()),
            "edits": edits, "more_edits": max(0, len(groups) - MAX_GROUPS)}


def analyze(text: str, rules: str = "v1", confusables: Confusables = DEFAULT) -> dict:
    """Everything the page shows for one text: the scan, a character map and all three policies."""
    if rules not in RULE_SETS:
        raise ValueError(f"rules must be one of {RULE_SETS}")
    report = scan(text, confusables, rules=rules)
    cover: Dict[int, List[int]] = {}
    findings = []
    for n, f in enumerate(report.findings):
        findings.append({"id": n, "index": f.index, "length": f.length, "kind": f.kind, "severity": f.severity,
                         "codepoints": f.codepoints, "detail": f.detail})
        for i in range(f.index, f.index + f.length):
            cover.setdefault(i, []).append(n)

    # The text as runs of ordinary characters and single flagged or kept characters.
    pieces: List[dict] = []
    start = 0
    for i, ch in enumerate(text):
        ids = cover.get(i)
        info = classify(ch)
        if ids is None and info is None:
            continue
        if start < i:
            pieces.append({"t": text[start:i]})
        pieces.append(_char_piece(ch, ids, None if ids else info.kind))
        start = i + 1
    if start < len(text):
        pieces.append({"t": text[start:]})

    return {
        "version": __version__, "rules": rules, "length": len(text), "words": len(text.split()),
        "suspicious": report.suspicious, "risk": report.risk, "max_severity": report.max_severity,
        "counts": report.counts, "kept_counts": report.legit_counts,
        "findings": findings, "pieces": pieces,
        "policies": {name: _policy_result(text, name, confusables) for name in POLICIES},
    }


def analyze_json(text: str, rules: str = "v1") -> str:
    """:func:`analyze` as ASCII JSON (what the in-browser page calls)."""
    return json.dumps(analyze(text, rules), ensure_ascii=True)
