"""Scanner and sanitizer on the RAID v2 evaluation set (CPU only).

* Scanner: share of texts flagged (any medium or high finding) per condition,
  with rule sets v1 and v2, and scanner AUROC (risk score) against clean text.
* Sanitizer: per policy, how many homoglyph, zero-width and whitespace texts it
  restores to their exact clean original, and how many clean texts it changes.

Writes ``results/defense.json``.

Usage:
    python -I experiments/raid_v2/defense_eval.py
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import ATTACKS, RESULTS, load_data, pairs, variant  # noqa: E402
from uniguard.metrics import auroc  # noqa: E402
from uniguard.scanner import scan  # noqa: E402


def main():
    started = time.time()
    evals, calib = load_data()
    src = list(pairs(evals).values())
    out = {"sources": len(src), "scanner": {}, "restoration": {}, "clean_changed": {}}
    for rules in ("v1", "v2"):
        risk = {}
        for cond in ("none",) + ATTACKS:
            reps = [scan(v[cond].text, rules=rules) for v in src]
            risk[cond] = [r.risk for r in reps]
            out["scanner"][f"{rules}|{cond}"] = {"flagged": sum(r.suspicious for r in reps), "n": len(reps)}
        for cond in ATTACKS:
            out["scanner"][f"{rules}|{cond}"]["auroc_vs_clean"] = round(auroc(risk[cond], risk["none"]), 4)
        cal = [scan(r.text, rules=rules).suspicious for r in calib]
        out["scanner"][f"{rules}|calibration_clean_human"] = {"flagged": sum(cal), "n": len(cal)}
        print(f"scanner {rules}: " + ", ".join(f"{c} {out['scanner'][f'{rules}|{c}']['flagged']}"
                                                for c in ("none",) + ATTACKS) + f" ({time.time() - started:.0f}s)",
              flush=True)
    for pol in ("minimal", "standard", "aggressive"):
        for cond in ATTACKS:
            ok = sum(variant(v[cond].text, pol) == v["none"].text for v in src)
            same_as_clean_policy = sum(variant(v[cond].text, pol) == variant(v["none"].text, pol) for v in src)
            out["restoration"][f"{pol}|{cond}"] = {"exact_original": ok, "equals_sanitized_clean": same_as_clean_policy,
                                                  "n": len(src)}
        out["clean_changed"][pol] = {"changed": sum(variant(v["none"].text, pol) != v["none"].text for v in src),
                                     "n": len(src)}
        print(f"{pol}: " + ", ".join(f"{c} {out['restoration'][f'{pol}|{c}']['exact_original']}" for c in ATTACKS) +
              f", clean changed {out['clean_changed'][pol]['changed']}", flush=True)
    out["seconds"] = round(time.time() - started)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "defense.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", os.path.join(RESULTS, "defense.json"))


if __name__ == "__main__":
    main()
