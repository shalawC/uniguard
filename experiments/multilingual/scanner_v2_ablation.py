"""Scanner rule sets v1 (frozen, as evaluated in v6) versus v2 (two visible-only cases at low severity).

v2 was designed on the original 400 Sorani paragraphs (``kurdish_sorani``) and is
tested on 400 held-out Sorani paragraphs from other articles
(``kurdish_sorani_heldout``), plus every other clean corpus and the RAID v2
evaluation set (attack recall and clean false positives). The sanitizer is the
same under both rule sets.

Usage:
    python -I experiments/multilingual/scanner_v2_ablation.py
"""

import json
import math
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from uniguard.datasets import load_jsonl  # noqa: E402
from uniguard.scanner import scan  # noqa: E402

CORPORA = ("persian", "kurdish_sorani", "kurdish_sorani_heldout", "arabic", "hindi", "japanese", "emoji_social")
RAID = os.path.join(HERE, "..", "raid_v2", "data", "eval.jsonl")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"flagged": k, "n": n, "rate": round(p, 4), "ci": [round(max(0, c - h), 4), round(min(1, c + h), 4)]}


def flags(texts, rules):
    kinds, k = Counter(), 0
    for t in texts:
        rep = scan(t, rules=rules)
        if rep.suspicious:
            k += 1
            kinds.update({f"{f.kind} ({f.severity})" for f in rep.findings if f.severity in ("medium", "high")})
    return k, kinds


def main():
    out = {"corpora": {}, "raid": {}}
    for name in CORPORA:
        path = os.path.join(HERE, "data", f"{name}.jsonl")
        if not os.path.exists(path):
            print(f"skip {name}: not fetched")
            continue
        with open(path, encoding="utf-8") as fh:
            texts = [json.loads(line)["text"] for line in fh if line.strip()]
        res = {}
        for rules in ("v1", "v2"):
            k, kinds = flags(texts, rules)
            res[rules] = {**wilson(k, len(texts)), "texts_by_finding": dict(kinds)}
        out["corpora"][name] = res
        print(f"{name:24s} v1 {res['v1']['rate']:.1%}  v2 {res['v2']['rate']:.1%}  (n={len(texts)})")
    if os.path.exists(RAID):
        recs = load_jsonl(RAID)
        for cond in ("none", "homoglyph", "zero_width_space", "whitespace"):
            texts = [r.text for r in recs if r.attack == cond]
            res = {rules: wilson(flags(texts, rules)[0], len(texts)) for rules in ("v1", "v2")}
            out["raid"][cond] = res
            print(f"RAID {cond:19s} v1 {res['v1']['rate']:.1%}  v2 {res['v2']['rate']:.1%}  (n={len(texts)})")
    path = os.path.join(HERE, "scanner_v2_ablation.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
