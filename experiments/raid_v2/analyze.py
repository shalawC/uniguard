"""Metrics for the RAID v2 evaluation from the cached per-text scores.

* AUROC (95% percentile-bootstrap CI, 1,000 resamples, machine and human texts
  resampled independently) for every detector, condition and policy.
* Deployed threshold tau: 1% FPR on the disjoint calibration split (clean
  human texts processed by the same policy), never on evaluation texts.
  TPR, FPR and paired evasion at tau, each with a Wilson 95% interval.
* Truncation control: clean texts cut to the visible span of their attacked
  version in each detector's own token window.
* Breakdowns by domain and by generator.

Writes ``results/metrics.json`` and prints the main tables.

Usage:
    python -I experiments/raid_v2/analyze.py [--bootstrap 1000]
"""

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import (FAMILIES, POLICIES, RESULTS, UNICODE_ATTACKS, load_cache, load_data, load_spans,  # noqa: E402
                    pairs, text_hash, variant)
from uniguard.metrics import auroc, evasion_rate, threshold_at_fpr  # noqa: E402

CONDITIONS = ("none", "homoglyph", "zero_width_space", "whitespace")
DETECTORS = [  # name, family, score key, display name
    ("loglik", "gpt2", "loglik", "Log-likelihood (GPT-2)"),
    ("logrank", "gpt2", "logrank", "Log-rank (GPT-2)"),
    ("entropy", "gpt2", "entropy", "Entropy (GPT-2)"),
    ("fast-detectgpt", "gpt2", "fast-detectgpt", "Fast-DetectGPT (GPT-2)"),
    ("qwen-fast-detectgpt", "qwen", "qwen-fast-detectgpt", "Fast-DetectGPT (Qwen2.5-0.5B)"),
    ("binoculars", "binoculars", "binoculars", "Binoculars (Qwen2.5-0.5B pair)"),
    ("roberta-openai", "roberta-openai", "roberta-openai", "RoBERTa-base GPT-2 detector"),
    ("radar", "radar", "radar", "RADAR (RoBERTa-large)"),
]
EXTRA = [("qwen-loglik", "qwen", "qwen-loglik", "Log-likelihood (Qwen2.5-0.5B)"),
         ("qwen-logrank", "qwen", "qwen-logrank", "Log-rank (Qwen2.5-0.5B)"),
         ("qwen-entropy", "qwen", "qwen-entropy", "Entropy (Qwen2.5-0.5B)")]


def rankdata(a):
    a = np.asarray(a, dtype=np.float64)
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(a))
    s = a[sorter]
    obs = np.r_[True, s[1:] != s[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def auroc_np(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.r_[pos, neg])
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def auroc_ci(pos, neg, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    vals = [auroc_np(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))])
            for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def rate(flags):
    flags = list(flags)
    p, lo, hi = wilson(sum(flags), len(flags))
    return {"rate": round(p, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(flags)}


class Scores:
    def __init__(self, families):
        self.cache = {f: load_cache(f) for f in families}

    def get(self, family, key, text):
        rec = self.cache[family].get(text_hash(text))
        if rec is None:
            raise KeyError(f"{family}: text not scored")
        return float("nan") if rec["s"] is None else rec["s"][key]

    def has(self, family):
        return bool(self.cache.get(family))


def evaluate(det, fam, key, evals, calib, scores, n_boot):
    S = lambda t: scores.get(fam, key, t)  # noqa: E731
    out = {"thresholds": {}, "conditions": {}}
    for pol in POLICIES:
        cal = [S(variant(r.text, pol)) for r in calib]
        cal = [s for s in cal if s == s]
        out["thresholds"][pol] = threshold_at_fpr(cal, 0.01)
    # In-sample threshold (on evaluation clean humans), as in the v6 paper, for comparison only.
    eval_clean_h = [S(r.text) for r in evals if r.attack == "none" and r.label == 0]
    out["threshold_in_sample_raw"] = threshold_at_fpr([s for s in eval_clean_h if s == s], 0.01)
    src = pairs(evals)
    for cond in CONDITIONS:
        for pol in POLICIES:
            tau = out["thresholds"][pol]
            rows = [v[cond] for v in src.values() if cond in v]
            pos = [S(variant(r.text, pol)) for r in rows if r.label == 1]
            neg = [S(variant(r.text, pol)) for r in rows if r.label == 0]
            pos, neg = [s for s in pos if s == s], [s for s in neg if s == s]
            a = auroc(pos, neg)
            assert abs(a - auroc_np(pos, neg)) < 1e-9
            res = {"auroc": round(a, 4), "n_machine": len(pos), "n_human": len(neg),
                   "tpr": rate(s > tau for s in pos), "fpr": rate(s > tau for s in neg)}
            if n_boot and pol in ("raw", "standard"):
                lo, hi = auroc_ci(pos, neg, n_boot)
                res["auroc_ci"] = [round(lo, 4), round(hi, 4)]
            if cond != "none":
                prs = [(S(variant(v["none"].text, pol)), S(variant(v[cond].text, pol)))
                       for v in src.values() if cond in v and v["none"].label == 1]
                prs = [(c, x) for c, x in prs if c == c and x == x]
                det_ = [(c, x) for c, x in prs if c > tau]
                ev = evasion_rate([c for c, _ in prs], [x for _, x in prs], tau)
                res["evasion"] = {**rate(x <= tau for _, x in det_), "rate": round(ev, 4) if ev == ev else ev}
            out["conditions"][f"{cond}|{pol}"] = res
    return out


def truncation(det, fam, key, evals, scores, tau, n_boot):
    S = lambda t: scores.get(fam, key, t)  # noqa: E731
    spans = load_spans(fam)
    src = pairs(evals)
    full = {sid: S(v["none"].text) for sid, v in src.items()}
    out = {}
    for attack in UNICODE_ATTACKS:
        cut, frac = {}, []
        for sid, v in src.items():
            n = spans[f"{sid}|{attack}"]
            cut[sid] = S(v["none"].text[:n])
            frac.append(n / len(v["none"].text))
        m = [sid for sid, v in src.items() if v["none"].label == 1]
        h = [sid for sid, v in src.items() if v["none"].label == 0]
        pos, neg = [cut[s] for s in m], [cut[s] for s in h]
        lo, hi = auroc_ci(pos, neg, n_boot) if n_boot else (float("nan"),) * 2
        ev = evasion_rate([full[s] for s in m], pos, tau)
        out[attack] = {"auroc": round(auroc(pos, neg), 4), "auroc_ci": [round(lo, 4), round(hi, 4)],
                       "tpr": rate(s > tau for s in pos), "fpr": rate(s > tau for s in neg),
                       "evasion": round(ev, 4), "mean_text_scored": round(float(np.mean(frac)), 4)}
    return out


def breakdown(det, fam, key, evals, scores, tau, field):
    S = lambda t: scores.get(fam, key, t)  # noqa: E731
    src = pairs(evals)
    groups = defaultdict(list)
    for sid, v in src.items():
        groups[getattr(v["none"], field)].append(v)
    humans = [v for v in src.values() if v["none"].label == 0]
    out = {}
    for g, vs in sorted(groups.items()):
        if g == "human":
            continue
        res = {}
        for cond in CONDITIONS:
            m = [S(v[cond].text) for v in vs if v["none"].label == 1]
            hh = [S(v[cond].text) for v in (vs if field == "domain" else humans) if v["none"].label == 0]
            r = {"auroc": round(auroc(m, hh), 4), "tpr": round(float(np.mean([s > tau for s in m])), 4),
                 "fpr": round(float(np.mean([s > tau for s in hh])), 4), "n_machine": len(m), "n_human": len(hh)}
            if cond != "none":
                ev = evasion_rate([S(v["none"].text) for v in vs if v["none"].label == 1], m, tau)
                r["evasion"] = round(ev, 4) if ev == ev else None
            res[cond] = r
        out[g] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--extra", action="store_true", help="also report the extra Qwen likelihood scores")
    args = ap.parse_args()
    evals, calib = load_data()
    scores = Scores(FAMILIES)
    os.makedirs(RESULTS, exist_ok=True)
    results = {"n_eval_sources": len(pairs(evals)), "n_calibration": len(calib), "detectors": {}}
    for det, fam, key, disp in DETECTORS + (EXTRA if args.extra else []):
        if not scores.has(fam):
            print(f"skip {det}: no scores for family {fam}")
            continue
        try:
            ev = evaluate(det, fam, key, evals, calib, scores, args.bootstrap)
        except KeyError as exc:
            print(f"skip {det}: {exc}")
            continue
        tau = ev["thresholds"]["raw"]
        ev["display"] = disp
        ev["truncation"] = truncation(det, fam, key, evals, scores, tau, args.bootstrap)
        ev["by_domain"] = breakdown(det, fam, key, evals, scores, tau, "domain")
        ev["by_generator"] = breakdown(det, fam, key, evals, scores, tau, "model")
        results["detectors"][det] = ev
        c = ev["conditions"]
        line = "  ".join(f"{cond[:4]} {c[cond + '|raw']['auroc']:.2f}" for cond in CONDITIONS)
        print(f"{disp:34s} AUROC {line} | std {c['homoglyph|standard']['auroc']:.2f}/"
              f"{c['zero_width_space|standard']['auroc']:.2f} | tau {tau:.4g}")
        for cond in CONDITIONS[1:]:
            x = c[f"{cond}|raw"]
            print(f"    {cond:17s} TPR {x['tpr']['rate']:.2f} FPR {x['fpr']['rate']:.2f} "
                  f"evasion {x['evasion']['rate']}")
        print(f"    clean: TPR {c['none|raw']['tpr']['rate']:.2f} FPR {c['none|raw']['fpr']['rate']:.3f}")
    with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    print("wrote", os.path.join(RESULTS, "metrics.json"))


if __name__ == "__main__":
    main()
