"""Two more clean corpora, fetched after the v6 check, with the same protocol as ``fetch_corpora.py``.

* ``japanese``: 400 Japanese Wikipedia paragraphs (``20231101.ja``), the CJK check.
* ``kurdish_sorani_heldout``: 400 Central Kurdish (Sorani) Wikipedia paragraphs from
  articles that share nothing with ``kurdish_sorani.jsonl``. The original 400 served
  to design the v2 scanner rules; this split is used only to test them.

Usage:
    python -I experiments/multilingual/fetch_heldout.py [--paragraphs 400] [--seed 0]
"""

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fetch_corpora as fc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paragraphs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "data"))
    args = ap.parse_args()
    info_path = os.path.join(args.out_dir, "fetch_info.json")
    with open(info_path, encoding="utf-8") as fh:
        info = json.load(fh)

    with open(os.path.join(args.out_dir, "kurdish_sorani.jsonl"), encoding="utf-8") as fh:
        used = {json.loads(line)["id"].split("#")[0] for line in fh if line.strip()}
    jobs = [("japanese", "20231101.ja", ()),
            ("kurdish_sorani_heldout", "20231101.ckb", used)]
    for corpus, config, exclude in jobs:
        if corpus in info["corpora"]:
            continue
        rng = random.Random(f"{args.seed}-{corpus}")
        texts, articles = fc.wiki_paragraphs(corpus, config, args.paragraphs, rng, exclude=exclude)
        overlap = {t["id"].split("#")[0] for t in texts} & set(exclude)
        assert not overlap, f"{corpus}: {len(overlap)} articles overlap the excluded set"
        info["corpora"][corpus] = {"source": f"wikimedia/wikipedia {config}", "license": "CC BY-SA 4.0",
                                   "texts": len(texts), "articles_read": articles,
                                   "excluded_articles": len(exclude)}
        fc._write(args.out_dir, corpus, texts)
        fc._save_info(info_path, info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
