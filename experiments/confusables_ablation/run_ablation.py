"""Built-in look-alike table (about 65 entries) versus the full Unicode UTS #39 confusables table.

Defensive measurements only, on existing text:

* RAID v2 evaluation set: scanner flag rate per condition, and how many homoglyph
  and zero-width texts ``standard`` restores to their exact clean original, plus
  how many clean texts it changes;
* every clean multilingual, CJK and emoji corpus: scanner flag rate and the share
  of texts ``standard`` changes (and changes visibly: NFC form differs).

``data/confusables.txt`` is UTS #39 version 18.0.0 from
https://www.unicode.org/Public/security/latest/confusables.txt (Unicode terms of use).

Usage:
    python -I experiments/confusables_ablation/run_ablation.py
"""

import json
import os
import sys
import time
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from uniguard.confusables import DEFAULT, load_confusables  # noqa: E402
from uniguard.datasets import load_jsonl  # noqa: E402
from uniguard.sanitizer import sanitize  # noqa: E402
from uniguard.scanner import scan  # noqa: E402

ML = os.path.join(HERE, "..", "multilingual", "data")
CORPORA = ("persian", "kurdish_sorani", "kurdish_sorani_heldout", "arabic", "hindi", "japanese", "emoji_social")
RAID = os.path.join(HERE, "..", "raid_v2", "data", "eval.jsonl")


def rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None}


def main():
    full = load_confusables(os.path.join(HERE, "data", "confusables.txt"))
    tables = {"builtin": DEFAULT, "uts39": full}
    out = {"table_sizes": {k: len(v.table) for k, v in tables.items()}, "raid": {}, "corpora": {}}
    started = time.time()
    recs = load_jsonl(RAID)
    by_src = {}
    for r in recs:
        by_src.setdefault(r.source_id or r.id, {})[r.attack] = r
    for name, conf in tables.items():
        res = {}
        for cond in ("none", "homoglyph", "zero_width_space", "whitespace"):
            texts = [v[cond].text for v in by_src.values() if cond in v]
            res[f"flagged|{cond}"] = rate(sum(scan(t, conf).suspicious for t in texts), len(texts))
        for cond in ("homoglyph", "zero_width_space"):
            ok = sum(sanitize(v[cond].text, "standard", conf).text == v["none"].text for v in by_src.values())
            res[f"restored|{cond}"] = rate(ok, len(by_src))
        clean = [v["none"].text for v in by_src.values()]
        res["clean_changed"] = rate(sum(sanitize(t, "standard", conf).text != t for t in clean), len(clean))
        out["raid"][name] = res
        print(f"RAID {name}: " + ", ".join(f"{k} {v['rate']}" for k, v in res.items()) +
              f" ({time.time() - started:.0f}s)", flush=True)
    for corpus in CORPORA:
        path = os.path.join(ML, f"{corpus}.jsonl")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            texts = [json.loads(line)["text"] for line in fh if line.strip()]
        res = {}
        for name, conf in tables.items():
            outs = [sanitize(t, "standard", conf).text for t in texts]
            res[name] = {
                "flagged": rate(sum(scan(t, conf).suspicious for t in texts), len(texts)),
                "changed": rate(sum(o != t for o, t in zip(outs, texts)), len(texts)),
                "changed_visibly": rate(sum(unicodedata.normalize("NFC", o) != unicodedata.normalize("NFC", t)
                                            for o, t in zip(outs, texts)), len(texts)),
            }
        out["corpora"][corpus] = res
        print(f"{corpus:24s} " + "  ".join(f"{n}: flag {r['flagged']['rate']:.1%} change {r['changed']['rate']:.1%}"
                                          for n, r in res.items()), flush=True)
    path = os.path.join(HERE, "ablation_results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
