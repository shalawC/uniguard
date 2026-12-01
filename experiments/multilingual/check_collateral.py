"""Scanner false positives and sanitizer collateral damage on clean multilingual text.

For every corpus in ``data/`` (see ``fetch_corpora.py``) it reports:

* how many texts contain legitimate special characters (ZWNJ, ZWJ, variation
  selectors, bidirectional marks, other format characters, combining marks),
* how many texts the scanner flags (any medium or high finding) and which
  finding kinds fire,
* for each sanitizer policy, how many texts it changes, by rule, and how many
  of those changes only alter the encoding (the NFC form of the output equals
  the NFC form of the input, so the text reads and means the same),
* whether ZWNJ, ZWJ, variation selectors and bidi marks survive each policy,
* examples of each kind of change and finding, written as code points.

Run with ``python -I`` (the corpora are downloaded data):
    python -I experiments/multilingual/check_collateral.py
"""

import argparse
import glob
import json
import os
import sys
import unicodedata
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from uniguard.sanitizer import sanitize  # noqa: E402
from uniguard.scanner import scan  # noqa: E402

POLICIES = ("minimal", "standard", "aggressive")
WATCH = {
    "ZWNJ": {0x200C},
    "ZWJ": {0x200D},
    "variation selector": set(range(0xFE00, 0xFE10)) | set(range(0xE0100, 0xE01F0)),
    "bidi mark": {0x200E, 0x200F, 0x061C},
    "bidi embedding/isolate": set(range(0x202A, 0x202F)) | set(range(0x2066, 0x206A)),
    "zero-width space": {0x200B},
    "byte-order mark": {0xFEFF},
    "no-break space": {0x00A0, 0x202F},
    "soft hyphen": {0x00AD},
}


def code_points(s, limit=12):
    out = " ".join(f"U+{ord(c):04X}" for c in s[:limit])
    return out + (" ..." if len(s) > limit else "")


def watched(text):
    return {name: sum(1 for c in text if ord(c) in cps) for name, cps in WATCH.items()}


def context(text, i, radius=6):
    """A few characters around position i, written as code points."""
    return code_points(text[max(0, i - radius):i + radius + 1], limit=2 * radius + 1)


def analyse(items, max_examples=8):
    texts = [it["text"] for it in items]
    rep = {"texts": len(texts), "characters": sum(len(t) for t in texts)}
    has = Counter()
    for t in texts:
        for name, n in watched(t).items():
            if n:
                has[name] += 1
        if any(unicodedata.category(c) == "Cf" for c in t):
            has["any format character (Cf)"] += 1
        if t != unicodedata.normalize("NFC", t):
            has["not in NFC form"] += 1
    rep["texts_containing"] = dict(has)

    flagged, kinds, examples, accepted = 0, Counter(), [], Counter()
    for t in texts:
        r = scan(t)
        accepted.update(r.legit_counts)
        serious = [f for f in r.findings if f.severity in ("medium", "high")]
        if serious:
            flagged += 1
            for f in serious:
                kinds[f"{f.kind} ({f.severity})"] += 1
            if len(examples) < max_examples:
                f = serious[0]
                examples.append({"kind": f.kind, "severity": f.severity, "detail": f.detail,
                                 "around": context(t, f.index)})
    rep["scanner"] = {"flagged": flagged, "flag_rate": round(flagged / len(texts), 4),
                      "finding_kinds": dict(kinds), "accepted_by_context_rules": dict(accepted),
                      "examples": examples}

    rep["policies"] = {}
    for pol in POLICIES:
        changed = encoding_only = 0
        rules, kept, lost, ex = Counter(), Counter(), Counter(), []
        for t in texts:
            res = sanitize(t, pol)
            before, after = watched(t), watched(res.text)
            for name in WATCH:
                kept[name] += min(before[name], after[name])
                lost[name] += max(before[name] - after[name], 0)
            if res.text == t:
                continue
            changed += 1
            same = unicodedata.normalize("NFC", res.text) == unicodedata.normalize("NFC", t)
            encoding_only += same
            for ch in res.changes:
                rules[ch.rule] += 1
                if len(ex) < max_examples and not same:
                    ex.append({"rule": ch.rule, "original": code_points(ch.original),
                               "replacement": code_points(ch.replacement) or "(removed)"})
        rep["policies"][pol] = {
            "changed": changed, "change_rate": round(changed / len(texts), 4),
            "encoding_only": encoding_only, "changed_meaningfully": changed - encoding_only,
            "changes_by_rule": dict(rules),
            "kept": {k: v for k, v in kept.items() if v or lost[k]},
            "removed_or_replaced": {k: v for k, v in lost.items() if v},
            "examples": ex,
        }
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "collateral_results.json"))
    args = ap.parse_args()
    results = {}
    for path in sorted(glob.glob(os.path.join(args.data_dir, "*.jsonl"))):
        name = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as fh:
            items = [json.loads(line) for line in fh if line.strip()]
        results[name] = analyse(items)
        r = results[name]
        pol = "  ".join(f"{p} {r['policies'][p]['change_rate']:.1%} "
                        f"({r['policies'][p]['changed_meaningfully']} meaningful)" for p in POLICIES)
        print(f"{name:15s} n={r['texts']:4d}  scanner flags {r['scanner']['flag_rate']:.1%}  {pol}", flush=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
