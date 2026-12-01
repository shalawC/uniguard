"""Why zero-width padding pushes GPT-2 detectors to extremes: a per-token look.

GPT-2 reads each clean and zero-width text exactly as the detectors do (first 512
tokens). Every predicted token is labelled by the characters it covers:

* padding: only U+200B,
* mixed:   U+200B plus other characters,
* content: no U+200B.

For each label the script reports the share of tokens, the mean observed
log-probability (what ``loglik`` averages), the share ranked first by the model
(``logrank``), the mean of sum p log p (the ``entropy`` score), and the label's
share of the Fast-DetectGPT numerator sum(log p - mu) and variance sum(sigma^2).
It also reports the four detector scores on clean versus zero-width text.

Usage:
    python experiments/raid_subset/zero_width_tokens.py [--device cuda]
"""

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from uniguard import zeroshot  # noqa: E402
from uniguard.datasets import load_jsonl  # noqa: E402
from uniguard.detectors import load_lm  # noqa: E402

ZWSP = "\u200b"
LABELS = ("padding", "mixed", "content")


def token_labels(tokenizer, text, ids):
    enc = tokenizer(text, truncation=True, max_length=512, return_offsets_mapping=True)
    assert list(enc["input_ids"]) == list(ids), "tokenization differs from the scoring pass"
    out = []
    for a, b in enc["offset_mapping"]:
        chars = text[a:b]
        z = chars.count(ZWSP)
        out.append("padding" if chars and z == len(chars) else "mixed" if z else "content")
    return out


def analyse(lm, text):
    logits, ids = lm.forward(text)
    labels = token_labels(lm.tokenizer, text, ids)[1:]  # predicted tokens only
    lp = zeroshot.log_softmax(logits[:-1].astype(np.float64))
    p = np.exp(lp)
    rows = np.arange(len(ids) - 1)
    ll = lp[rows, ids[1:]]
    rank1 = lp.argmax(axis=1) == ids[1:]
    mean = (p * lp).sum(axis=-1)
    var = (p * lp ** 2).sum(axis=-1) - mean ** 2
    per = {}
    for lab in LABELS:
        m = np.array([x == lab for x in labels])
        per[lab] = {"n": int(m.sum()), "ll_sum": float(ll[m].sum()), "rank1": int(rank1[m].sum()),
                    "mean_sum": float(mean[m].sum()), "num": float((ll[m] - mean[m]).sum()),
                    "var": float(var[m].sum())}
    scores = zeroshot.white_box_scores(logits, ids)
    return per, scores


def summarise(results):
    total = sum(r[0][lab]["n"] for r in results for lab in LABELS)
    num_total = sum(r[0][lab]["num"] for r in results for lab in LABELS)
    var_total = sum(r[0][lab]["var"] for r in results for lab in LABELS)
    out = {}
    for lab in LABELS:
        n = sum(r[0][lab]["n"] for r in results)
        if not n:
            continue
        out[lab] = {
            "share_of_tokens": round(n / total, 4),
            "mean_logprob": round(sum(r[0][lab]["ll_sum"] for r in results) / n, 4),
            "share_ranked_first": round(sum(r[0][lab]["rank1"] for r in results) / n, 4),
            "mean_sum_p_log_p": round(sum(r[0][lab]["mean_sum"] for r in results) / n, 4),
            "share_of_fdg_numerator": round(sum(r[0][lab]["num"] for r in results) / num_total, 4),
            "share_of_fdg_variance": round(sum(r[0][lab]["var"] for r in results) / var_total, 4),
        }
    out["detector_scores_mean"] = {k: round(statistics.mean(r[1][k] for r in results), 4)
                                   for k in results[0][1]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "raid_subset.jsonl"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "zero_width_tokens.json"))
    args = ap.parse_args()

    records = [r for r in load_jsonl(args.data) if r.attack in ("none", "zero_width_space")]
    lm = load_lm("gpt2", device=args.device, max_tokens=512, dtype="float32")
    started = time.time()
    groups = {}
    for k, r in enumerate(records, 1):
        key = f"{r.attack}_{'machine' if r.label == 1 else 'human'}"
        groups.setdefault(key, []).append(analyse(lm, r.text))
        if k % 250 == 0:
            print(f"  {k}/{len(records)} texts ({time.time() - started:.0f}s)", flush=True)
    summary = {key: summarise(res) for key, res in sorted(groups.items())}
    summary["seconds"] = round(time.time() - started)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
