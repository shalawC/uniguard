"""Score the RAID subset, raw and after each sanitization policy.

Default: four GPT-2 detectors. GPT-2 reads each distinct text once, and loglik,
logrank, entropy and Fast-DetectGPT (white-box) all come from that single pass.
With ``--classifier MODEL``: a supervised Hugging Face sequence classifier.
Results go to one CSV per detector.

Usage:
    python experiments/raid_subset/run_detectors.py [--model gpt2] [--device cuda] [--bootstrap 1000]
    python experiments/raid_subset/run_detectors.py --classifier openai-community/roberta-base-openai-detector
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from uniguard import zeroshot  # noqa: E402
from uniguard.datasets import load_jsonl  # noqa: E402
from uniguard.detectors import HFClassifier, load_lm  # noqa: E402
from uniguard.evaluate import evaluate_detector, write_csv  # noqa: E402

NAMES = ("loglik", "logrank", "entropy", "fast-detectgpt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "raid_subset.jsonl"))
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--classifier", help="evaluate this Hugging Face classifier instead of the GPT-2 detectors")
    args = ap.parse_args()

    records = load_jsonl(args.data)
    policies = (None, "minimal", "standard", "aggressive")
    if args.classifier:
        started = time.time()
        det = HFClassifier(args.classifier, device=args.device, max_tokens=args.max_tokens)
        label = det.model.config.id2label[det.machine_index]
        print(f"{len(records)} records; {args.classifier} on {det.device}; machine label: {label!r}")
        rows = evaluate_detector(records, det, policies=policies, bootstrap=args.bootstrap)
        slug = args.classifier.replace("/", "_")
        out = os.path.join(args.out_dir, f"results_{slug}.csv")
        write_csv(rows, out)
        print(f"classifier: wrote {out}")
        with open(os.path.join(args.out_dir, f"run_info_{slug}.json"), "w", encoding="utf-8") as fh:
            json.dump({"model": args.classifier, "device": det.device, "machine_label": label,
                       "max_tokens": args.max_tokens, "seconds": round(time.time() - started)}, fh, indent=2)
        return

    lm = load_lm(args.model, device=args.device, max_tokens=args.max_tokens)
    print(f"{len(records)} records; {args.model} on {lm.device} ({lm.dtype})")
    cache = {}
    started = time.time()

    def scores(text):
        if text not in cache:
            try:
                cache[text] = zeroshot.white_box_scores(*lm.forward(text))
            except ValueError:  # too short to score
                cache[text] = {n: float("nan") for n in NAMES}
            if len(cache) % 250 == 0:
                print(f"  scored {len(cache)} distinct texts ({time.time() - started:.0f}s)", flush=True)
        return cache[text]

    for name in NAMES:
        rows = evaluate_detector(records, lambda texts, n=name: [scores(t)[n] for t in texts],
                                 policies=(None, "minimal", "standard", "aggressive"),
                                 bootstrap=args.bootstrap)
        out = os.path.join(args.out_dir, f"results_{args.model.replace('/', '_')}_{name}.csv")
        write_csv(rows, out)
        print(f"{name}: wrote {out}")
    with open(os.path.join(args.out_dir, "run_info.json"), "w", encoding="utf-8") as fh:
        json.dump({"model": args.model, "device": lm.device, "dtype": lm.dtype,
                   "max_tokens": args.max_tokens, "distinct_texts_scored": len(cache),
                   "seconds": round(time.time() - started)}, fh, indent=2)


if __name__ == "__main__":
    main()
