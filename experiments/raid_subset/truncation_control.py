"""Clean-truncation control: how much of the attack effect is the shorter scored span?

Detectors read at most 512 tokens. The attacks inflate the token count, so a
homoglyph or zero-width text is scored on a shorter visible span than its clean
original. This script cuts every clean text to exactly the visible span that its
own attacked version had inside the token window, and scores it with the same
detectors and the same deployed thresholds (1% FPR on full clean human text).

If the cut clean texts score like the full clean texts, the shorter span explains
little and the characters themselves cause the attack effect.

Spans are measured with each detector's own tokenizer: 512 GPT-2 tokens for the
zero-shot detectors, 510 RoBERTa tokens (512 minus two special tokens) for the
classifier.

Usage:
    python experiments/raid_subset/truncation_control.py [--device cuda] [--bootstrap 1000]
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from uniguard import zeroshot  # noqa: E402
from uniguard.datasets import load_jsonl  # noqa: E402
from uniguard.detectors import HFClassifier, load_lm  # noqa: E402
from uniguard.metrics import auroc, bootstrap_ci, evasion_rate, threshold_at_fpr  # noqa: E402

ZWSP = "\u200b"
ATTACKS = ("homoglyph", "zero_width_space")
ZERO_SHOT = ("loglik", "logrank", "entropy", "fast-detectgpt")
CLASSIFIER = "openai-community/roberta-base-openai-detector"


def visible_span(tokenizer, attacked: str, clean: str, attack: str, content_tokens: int) -> int:
    """Number of clean characters whose attacked counterparts fall inside the token window."""
    if attack == "zero_width_space":
        assert attacked.replace(ZWSP, "") == clean, "zero-width text is not clean text plus U+200B"
    else:
        assert len(attacked) == len(clean), "homoglyph text is not a one-to-one substitution"
    enc = tokenizer(attacked, add_special_tokens=False, return_offsets_mapping=True)
    if len(enc["input_ids"]) <= content_tokens:
        return len(clean)
    end = enc["offset_mapping"][content_tokens - 1][1]
    covered = attacked[:end]
    return len(covered.replace(ZWSP, "")) if attack == "zero_width_space" else end


def metrics_row(detector, condition, pos, neg, clean_pos, thr, bootstrap, spans):
    lo, hi = bootstrap_ci(auroc, pos, neg, n_boot=bootstrap) if bootstrap else (float("nan"),) * 2
    row = {
        "detector": detector,
        "condition": condition,
        "auroc": round(auroc(pos, neg), 4),
        "auroc_ci_low": round(lo, 4),
        "auroc_ci_high": round(hi, 4),
        "tpr_deploy": round(sum(s > thr for s in pos) / len(pos), 4),
        "fpr_deploy": round(sum(s > thr for s in neg) / len(neg), 4),
        "threshold_deploy": thr,
        "mean_text_scored": round(statistics.mean(spans), 4),
    }
    ev = evasion_rate(clean_pos, pos, thr) if condition != "clean_full" else float("nan")
    row["evasion_deploy"] = round(ev, 4) if ev == ev else ev
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "raid_subset.jsonl"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(HERE, "truncation_control.csv"))
    args = ap.parse_args()

    records = load_jsonl(args.data)
    clean = {r.id: r for r in records if r.attack == "none"}
    attacked = {(r.source_id, r.attack): r for r in records if r.attack in ATTACKS}
    ids = sorted(clean)
    started = time.time()

    lm = load_lm("gpt2", device=args.device, max_tokens=512, dtype="float32")
    clf = HFClassifier(CLASSIFIER, device=args.device, max_tokens=512)
    families = [("gpt2", lm.tokenizer, 512), ("roberta", clf.tokenizer, 510)]

    # Visible span of each clean text under each attack, per tokenizer.
    spans = {}
    for fam, tok, n_tok in families:
        for i in ids:
            for attack in ATTACKS:
                spans[(fam, i, attack)] = visible_span(tok, attacked[(i, attack)].text, clean[i].text, attack, n_tok)
    print(f"spans measured ({time.time() - started:.0f}s)", flush=True)

    zs_cache, clf_cache = {}, {}

    def zs(text):
        if text not in zs_cache:
            zs_cache[text] = zeroshot.white_box_scores(*lm.forward(text))
            if len(zs_cache) % 250 == 0:
                print(f"  GPT-2 scored {len(zs_cache)} texts ({time.time() - started:.0f}s)", flush=True)
        return zs_cache[text]

    def cl(text):
        if text not in clf_cache:
            clf_cache[text] = clf([text])[0]
        return clf_cache[text]

    rows, summary = [], {}
    detectors = [(name, "gpt2", lambda t, n=name: zs(t)[n]) for name in ZERO_SHOT]
    detectors.append(("roberta-classifier", "roberta", cl))
    for det, fam, score in detectors:
        full = {i: score(clean[i].text) for i in ids}
        machine = [i for i in ids if clean[i].label == 1]
        human = [i for i in ids if clean[i].label == 0]
        thr = threshold_at_fpr([full[i] for i in human], 0.01)
        clean_pos = [full[i] for i in machine]
        rows.append(metrics_row(det, "clean_full", clean_pos, [full[i] for i in human], clean_pos, thr,
                                args.bootstrap, [1.0] * len(ids)))
        for attack in ATTACKS:
            cut = {i: score(clean[i].text[:spans[(fam, i, attack)]]) for i in ids}
            frac = [spans[(fam, i, attack)] / len(clean[i].text) for i in ids]
            rows.append(metrics_row(det, f"clean_cut_to_{attack}_span", [cut[i] for i in machine],
                                    [cut[i] for i in human], clean_pos, thr, args.bootstrap, frac))
        print(f"{det}: done ({time.time() - started:.0f}s)", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for fam, _, _ in families:
        for attack in ATTACKS:
            fr = [spans[(fam, i, attack)] / len(clean[i].text) for i in ids]
            summary[f"{fam}_{attack}_mean_text_scored"] = round(statistics.mean(fr), 4)
    summary.update({"gpt2_texts_scored": len(zs_cache), "classifier_texts_scored": len(clf_cache),
                    "seconds": round(time.time() - started)})
    with open(os.path.splitext(args.out)[0] + "_info.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {args.out}")
    for r in rows:
        print(f"  {r['detector']:18s} {r['condition']:34s} AUROC {r['auroc']:.3f} "
              f"[{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}]  TPR {r['tpr_deploy']:.2f}  "
              f"FPR {r['fpr_deploy']:.2f}  evasion {r['evasion_deploy']}")


if __name__ == "__main__":
    main()
