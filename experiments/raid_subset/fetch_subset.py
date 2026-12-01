"""Fetch a paired RAID subset through the Hugging Face dataset viewer API.

RAID (Dugan et al., ACL 2024; MIT license) ships as an 11.8 GB train.csv. The
dataset viewer API can filter its converted part (2.27 million rows) row by
row, so this script fetches only what the experiment needs:

* N clean machine-generated texts and N clean human-written texts, sampled at
  random positions (spread across RAID's models, domains and decoding settings);
* for each, its attacked versions (default: homoglyph, zero_width_space, and
  whitespace as an ASCII-only control), matched through ``adv_source_id``.

Only sources that have every requested attacked version are kept. Output is
JSONL in the format ``uniguard.datasets.load_jsonl`` reads.

Usage:
    python experiments/raid_subset/fetch_subset.py --n 250
"""

import argparse
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from collections import Counter

API = "https://datasets-server.huggingface.co/filter"
DATASET, CONFIG, SPLIT = "liamdugan/raid", "raid", "train"
KEEP = ("id", "adv_source_id", "source_id", "model", "decoding", "repetition_penalty",
        "attack", "domain", "generation")
HERE = os.path.dirname(os.path.abspath(__file__))
_ID = re.compile(r"^[0-9a-fA-F-]+$")


def query(where, offset=0, length=100, retries=6):
    params = urllib.parse.urlencode({"dataset": DATASET, "config": CONFIG, "split": SPLIT,
                                     "where": where, "offset": offset, "length": length})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{API}?{params}", timeout=120) as resp:
                return json.load(resp)
        except Exception as exc:  # rate limits, timeouts, transient errors
            wait = 2 ** attempt
            print(f"  request failed ({exc}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("the dataset viewer API kept failing; try again later")


def sample_sources(where, n, rng, block=10):
    """About ``n`` rows from random positions, in blocks of ``block`` consecutive rows."""
    total = query(where, length=1)["num_rows_total"]
    rows, seen = [], set()
    while len(rows) < n:
        for r in query(where, rng.randrange(0, max(total - block, 1)), block)["rows"]:
            row = r["row"]
            if row["id"] not in seen:
                seen.add(row["id"])
                rows.append(row)
    return rows


def attacked_versions(ids, attacks, chunk=25):
    attack_cond = " OR ".join(f"\"attack\"='{a}'" for a in attacks)
    out = []
    for i in range(0, len(ids), chunk):
        part = [x for x in ids[i:i + chunk] if _ID.match(x)]
        id_cond = " OR ".join(f"\"adv_source_id\"='{x}'" for x in part)
        out += [r["row"] for r in query(f"({id_cond}) AND ({attack_cond})", length=100)["rows"]]
    return out


def to_record(row):
    rec = {k: row[k] for k in KEEP}
    rec["text"] = rec.pop("generation")
    rec["label"] = 0 if row["model"] == "human" else 1
    rec["raid_source_id"] = rec.pop("source_id")  # RAID's id for the underlying document
    rec["source_id"] = row["adv_source_id"]       # id of the clean (unattacked) row
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250, help="clean sources per class (machine, human)")
    ap.add_argument("--attacks", nargs="+", default=["homoglyph", "zero_width_space", "whitespace"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "raid_subset.jsonl"))
    args = ap.parse_args()
    rng = random.Random(args.seed)

    records = []
    for name, cond in (("machine", "\"attack\"='none' AND \"model\"!='human'"),
                       ("human", "\"attack\"='none' AND \"model\"='human'")):
        print(f"sampling {name} sources ...")
        sources = sample_sources(cond, int(args.n * 1.5), rng)
        print(f"fetching attacked versions of {len(sources)} {name} sources ...")
        versions = attacked_versions([s["id"] for s in sources], args.attacks)
        by_source = {}
        for v in versions:
            by_source.setdefault(v["adv_source_id"], {})[v["attack"]] = v
        complete = [s for s in sources if set(args.attacks) <= set(by_source.get(s["id"], {}))]
        rng.shuffle(complete)
        kept = complete[: args.n]
        print(f"  {len(complete)} of {len(sources)} sources have every attack; keeping {len(kept)}")
        for s in kept:
            records.append(to_record(s))
            records += [to_record(by_source[s["id"]][a]) for a in args.attacks]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} rows ({os.path.getsize(args.out) / 1e6:.1f} MB) to {args.out}")
    print("rows per (attack, label):", dict(Counter((r["attack"], r["label"]) for r in records)))
    print("machine models:", dict(Counter(r["model"] for r in records if r["label"] == 1 and r["attack"] == "none")))
    print("domains:", dict(Counter(r["domain"] for r in records if r["attack"] == "none")))


if __name__ == "__main__":
    main()
