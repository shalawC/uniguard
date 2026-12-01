"""Fetch clean multilingual and emoji-heavy text through the Hugging Face dataset viewer API.

* Wikipedia (``wikimedia/wikipedia``, 2023-11-01 dumps, CC BY-SA 4.0): Persian (fa),
  Central Kurdish / Sorani (ckb), Arabic (ar) and Hindi (hi). Paragraphs of
  200-2,000 characters, at most 3 per article, from articles at random positions.
* StockTwits posts (``ElKulako/stocktwits-emoji``, MIT): random posts that contain
  at least one emoji.

Nothing here is attacked text: these corpora measure the cost of a defense on
legitimate writing. Output: one JSONL file per corpus in ``data/`` (fields
``corpus``, ``source``, ``id``, ``text``) and ``data/fetch_info.json``.

Usage:
    python experiments/multilingual/fetch_corpora.py [--paragraphs 400] [--posts 1000] [--seed 0]
"""

import argparse
import json
import os
import random
import time
import urllib.parse
import urllib.request

API = "https://datasets-server.huggingface.co/rows"
HERE = os.path.dirname(os.path.abspath(__file__))
WIKI = {"persian": "20231101.fa", "kurdish_sorani": "20231101.ckb", "arabic": "20231101.ar", "hindi": "20231101.hi"}
POSTS = ("ElKulako/stocktwits-emoji", "default", "train")


def rows(dataset, config, split, offset, length, retries=8):
    params = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                     "offset": offset, "length": length})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{API}?{params}", timeout=120) as resp:
                data = json.load(resp)
            time.sleep(3)  # stay well inside the API's rate limits
            return data
        except Exception as exc:  # rate limits, timeouts, transient errors
            retry_after = getattr(getattr(exc, "headers", None), "get", lambda *_: None)("Retry-After")
            wait = int(retry_after) if retry_after and str(retry_after).isdigit() else 15 * 2 ** attempt
            print(f"  request failed ({exc}); retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("the dataset viewer API kept failing; try again later")


def is_emoji(ch):
    o = ord(ch)
    return (0x1F000 <= o <= 0x1FAFF or 0x2600 <= o <= 0x27BF or 0x2300 <= o <= 0x23FF
            or 0x2B00 <= o <= 0x2BFF or 0x1F1E6 <= o <= 0x1F1FF)


def wiki_paragraphs(corpus, config, n, rng, per_article=3, min_chars=200, max_chars=2000, exclude=()):
    """``exclude``: article ids never to use (for a held-out split disjoint from an earlier sample)."""
    total = rows("wikimedia/wikipedia", config, "train", 0, 1)["num_rows_total"]
    out, seen = [], set(exclude)
    while len(out) < n:
        for r in rows("wikimedia/wikipedia", config, "train", rng.randrange(0, total - 25), 25)["rows"]:
            art = r["row"]
            if art["id"] in seen:
                continue
            seen.add(art["id"])
            paras = [p.strip() for p in art["text"].split("\n") if min_chars <= len(p.strip()) <= max_chars]
            rng.shuffle(paras)
            for k, p in enumerate(paras[:per_article]):
                out.append({"corpus": corpus, "source": f"wikimedia/wikipedia {config}",
                            "id": f"{art['id']}#{k}", "text": p})
    rng.shuffle(out)
    return out[:n], len(seen) - len(set(exclude))


def emoji_posts(n, rng):
    dataset, config, split = POSTS
    total = rows(dataset, config, split, 0, 1)["num_rows_total"]
    out, seen = [], set()
    while len(out) < n:
        start = rng.randrange(0, total - 100)
        for k, r in enumerate(rows(dataset, config, split, start, 100)["rows"]):
            text = r["row"]["text"]
            if start + k in seen or not any(is_emoji(c) for c in text):
                continue
            seen.add(start + k)
            out.append({"corpus": "emoji_social", "source": dataset, "id": str(start + k), "text": text})
    rng.shuffle(out)
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paragraphs", type=int, default=400, help="Wikipedia paragraphs per language")
    ap.add_argument("--posts", type=int, default=1000, help="StockTwits posts with emoji")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "data"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    info_path = os.path.join(args.out_dir, "fetch_info.json")
    info = {"seed": args.seed, "corpora": {}}
    if os.path.exists(info_path):  # resume: keep corpora already fetched
        with open(info_path, encoding="utf-8") as fh:
            info = json.load(fh)
    for corpus, config in WIKI.items():
        if corpus in info["corpora"]:
            continue
        crng = random.Random(f"{args.seed}-{corpus}")  # each corpus reproducible on its own
        texts, articles = wiki_paragraphs(corpus, config, args.paragraphs, crng)
        info["corpora"][corpus] = {"source": f"wikimedia/wikipedia {config}", "license": "CC BY-SA 4.0",
                                   "texts": len(texts), "articles_read": articles}
        _write(args.out_dir, corpus, texts)
        _save_info(info_path, info)
    if "emoji_social" not in info["corpora"]:
        posts = emoji_posts(args.posts, random.Random(f"{args.seed}-emoji_social"))
        info["corpora"]["emoji_social"] = {"source": POSTS[0], "license": "MIT (dataset card)", "texts": len(posts)}
        _write(args.out_dir, "emoji_social", posts)
        _save_info(info_path, info)
    print(json.dumps(info, indent=2))


def _save_info(path, info):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)


def _write(out_dir, corpus, items):
    path = os.path.join(out_dir, f"{corpus}.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{corpus}: {len(items)} texts -> {path}", flush=True)


if __name__ == "__main__":
    main()
