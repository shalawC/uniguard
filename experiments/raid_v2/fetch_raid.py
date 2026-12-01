"""Fetch a larger paired RAID sample plus a disjoint calibration split.

RAID (Dugan et al., ACL 2024; MIT license) ships as an 11.8 GB train.csv. The
Hugging Face dataset viewer has converted the part covering three domains
(abstracts, books, news; all 11 generators), and its filter API can query
that part row by row. Sorting by RAID's row ``id`` (a random UUID) gives a
reproducible random sample: rows after a seed-derived UUID, in id order.

Output (JSONL, one record per row, ``uniguard.datasets.load_jsonl`` format):

* ``eval.jsonl``: for every sampled source, the clean text and its
  ``homoglyph``, ``zero_width_space`` and ``whitespace`` versions, paired
  through ``source_id``. Machine sources are stratified over domain x
  generator; human sources over domain.
* ``calibration.jsonl``: clean human texts used only to set each detector's
  deployed threshold. None shares a RAID document (``raid_source_id``) with
  any evaluation row, human or machine.
* ``fetch_info.json``: counts and settings.

Usage:
    python -I experiments/raid_v2/fetch_raid.py --machine 1000 --human 1000 --calibration 1000
"""

import argparse
import hashlib
import json
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

API = "https://datasets-server.huggingface.co/filter"
DATASET, CONFIG, SPLIT = "liamdugan/raid", "raid", "train"
DOMAINS = ("abstracts", "books", "news")
MODELS = ("chatgpt", "gpt4", "gpt3", "gpt2", "cohere", "cohere-chat", "llama-chat", "mistral",
          "mistral-chat", "mpt", "mpt-chat")
ATTACKS = ("homoglyph", "zero_width_space", "whitespace")
KEEP = ("id", "adv_source_id", "source_id", "model", "decoding", "repetition_penalty", "attack", "domain",
        "generation")
HERE = os.path.dirname(os.path.abspath(__file__))
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def query(where, orderby=None, length=100, retries=8):
    params = {"dataset": DATASET, "config": CONFIG, "split": SPLIT, "where": where, "length": length}
    if orderby:
        params["orderby"] = orderby
    url = f"{API}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                return json.load(resp)
        except Exception as exc:  # rate limits, timeouts, transient errors
            wait = 10 * 2 ** min(attempt, 5)
            print(f"  request failed ({exc}); retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("the dataset viewer API kept failing; try again later")


def start_uuid(seed, *parts):
    """A seed-derived point in UUID space; rows after it in id order form the sample."""
    h = hashlib.sha256("|".join([str(seed), *parts]).encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def sample_clean(domain, model, n, seed):
    """Up to ``n`` clean rows of (domain, model), in id order from a seed-derived UUID (wrapping round)."""
    base = f"\"attack\"='none' AND \"domain\"='{domain}' AND \"model\"='{model}'"
    start = start_uuid(seed, domain, model)
    rows, last = [], start
    for wrapped in (False, True):
        while len(rows) < n:
            cond = f"{base} AND \"id\" > '{last}'" if not wrapped else f"{base} AND \"id\" > '{last}' AND \"id\" <= '{start}'"
            batch = [r["row"] for r in query(cond, orderby="\"id\" ASC", length=min(100, n - len(rows)))["rows"]]
            if not batch:
                break
            rows += batch
            last = batch[-1]["id"]
        if len(rows) >= n:
            break
        last = "00000000-0000-0000-0000-000000000000"
    return rows[:n]


def attacked_versions(ids, chunk=10):
    attack_cond = " OR ".join(f"\"attack\"='{a}'" for a in ATTACKS)
    out = []
    ids = [x for x in ids if _UUID.match(x)]
    for i in range(0, len(ids), chunk):
        id_cond = " OR ".join(f"\"adv_source_id\"='{x}'" for x in ids[i:i + chunk])
        res = query(f"({id_cond}) AND ({attack_cond})", length=100)
        out += [r["row"] for r in res["rows"]]
    return out


def to_record(row):
    rec = {k: row[k] for k in KEEP}
    rec["text"] = rec.pop("generation")
    rec["label"] = 0 if row["model"] == "human" else 1
    rec["raid_source_id"] = rec.pop("source_id")  # RAID's id for the underlying document
    rec["source_id"] = row["adv_source_id"] or row["id"]  # id of the clean (unattacked) row
    return rec


_CHECKPOINT = None


def checkpointed(key, fn):
    """Run ``fn()`` once per key; results are kept in ``<out-dir>/partial/<key>.json`` so a rerun resumes."""
    if _CHECKPOINT is None:
        return fn()
    path = os.path.join(_CHECKPOINT, key.replace("/", "_") + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    res = fn()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False)
    return res


def complete_sources(rows):
    """Clean rows that have every attacked version, with those versions."""
    versions = defaultdict(dict)
    for v in attacked_versions([r["id"] for r in rows]):
        versions[v["adv_source_id"]][v["attack"]] = v
    return [(r, versions[r["id"]]) for r in rows if set(ATTACKS) <= set(versions[r["id"]])]


def split_counts(total, cells):
    q, r = divmod(total, len(cells))
    return {c: q + (1 if i < r else 0) for i, c in enumerate(cells)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", type=int, default=1000, help="machine sources, stratified over domain x generator")
    ap.add_argument("--human", type=int, default=1000, help="human sources, stratified over domain")
    ap.add_argument("--calibration", type=int, default=1000, help="clean human texts for thresholds only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "data"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    global _CHECKPOINT
    _CHECKPOINT = os.path.join(args.out_dir, "partial")
    os.makedirs(_CHECKPOINT, exist_ok=True)
    started = time.time()

    eval_records, eval_docs = [], set()
    machine_cells = [(d, m) for d in DOMAINS for m in MODELS]
    for (d, m), need in split_counts(args.machine, machine_cells).items():
        picked, tried = [], 0
        while len(picked) < need:
            rows = sample_clean(d, m, int(need * 1.6) + 10 + tried, args.seed)[tried:]
            if not rows:
                break
            tried += len(rows)
            got = checkpointed(f"machine-{d}-{m}-{tried}", lambda: complete_sources(rows))
            picked += [tuple(x) for x in got][: need - len(picked)]
        print(f"machine {d}/{m}: {len(picked)} of {need} ({time.time() - started:.0f}s)", flush=True)
        for clean, vers in picked:
            eval_records.append(to_record(clean))
            eval_records += [to_record(vers[a]) for a in ATTACKS]
            eval_docs.add(clean["source_id"])

    calib_records = []
    human_need = split_counts(args.human, list(DOMAINS))
    calib_need = split_counts(args.calibration, list(DOMAINS))
    for d in DOMAINS:
        n_pool = int((human_need[d] + calib_need[d]) * 1.8) + 50
        pool = checkpointed(f"human-pool-{d}-{n_pool}", lambda: sample_clean(d, "human", n_pool, args.seed))
        cand = pool[: int(human_need[d] * 1.4) + 20]
        picked = [tuple(x) for x in checkpointed(f"human-{d}-{len(cand)}", lambda: complete_sources(cand))]
        picked = picked[: human_need[d]]
        for clean, vers in picked:
            eval_records.append(to_record(clean))
            eval_records += [to_record(vers[a]) for a in ATTACKS]
            eval_docs.add(clean["source_id"])
        used = {clean["id"] for clean, _ in picked}
        calib = [r for r in pool if r["id"] not in used and r["source_id"] not in eval_docs][: calib_need[d]]
        calib_records += [to_record(r) for r in calib]
        print(f"human {d}: {len(picked)} eval of {human_need[d]}, {len(calib)} calibration of {calib_need[d]} "
              f"({time.time() - started:.0f}s)", flush=True)

    # Calibration documents must not appear anywhere in the evaluation set.
    assert not {r["raid_source_id"] for r in calib_records} & {r["raid_source_id"] for r in eval_records}
    for name, recs in (("eval.jsonl", eval_records), ("calibration.jsonl", calib_records)):
        with open(os.path.join(args.out_dir, name), "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    clean_eval = [r for r in eval_records if r["attack"] == "none"]
    info = {
        "source": f"{DATASET} ({CONFIG}/{SPLIT}) via the dataset viewer filter API",
        "domains": DOMAINS, "attacks": ATTACKS, "seed": args.seed,
        "eval_rows": len(eval_records), "calibration_rows": len(calib_records),
        "eval_sources_by_label": dict(Counter(r["label"] for r in clean_eval)),
        "machine_by_model": dict(Counter(r["model"] for r in clean_eval if r["label"] == 1)),
        "by_domain_and_label": {f"{d}/{l}": n for (d, l), n in Counter((r["domain"], r["label"]) for r in clean_eval).items()},
        "machine_by_decoding": dict(Counter(f"{r['decoding']}/{r['repetition_penalty']}" for r in clean_eval if r["label"] == 1)),
        "calibration_by_domain": dict(Counter(r["domain"] for r in calib_records)),
        "seconds": round(time.time() - started),
    }
    with open(os.path.join(args.out_dir, "fetch_info.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
