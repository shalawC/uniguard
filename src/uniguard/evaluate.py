"""Evaluation harness: detector robustness with and without sanitization.

A *detector* is any callable ``detector(texts: list[str]) -> list[float]``
returning one score per text, higher = more likely machine-generated. Wrap
Fast-DetectGPT, Binoculars, a RoBERTa classifier, etc. in such a function.

For every attack in the data and every policy (``None`` = raw text), the
harness reports AUROC and TPR at a fixed FPR, with the threshold set two ways:

* ``tpr_group``  - threshold calibrated on human texts of the same attack group;
* ``tpr_deploy`` - threshold calibrated on *clean* human texts (what a deployed
                   detector would actually use), then applied to attacked text.

For paired data (attacked rows whose ``source_id`` is the ``id`` of a clean
row), ``evasion_deploy`` is the share of machine texts that are detected when
clean but missed after the attack, at the deploy threshold.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Union

from .confusables import DEFAULT, Confusables
from .datasets import Record
from .metrics import auroc, bootstrap_ci, evasion_rate, threshold_at_fpr, tpr_at_fpr
from .sanitizer import Policy, sanitize
from .scanner import scan

Detector = Callable[[List[str]], Sequence[float]]
PolicyLike = Optional[Union[str, Policy]]


def _policy_name(p: PolicyLike) -> str:
    if p is None:
        return "raw"
    return p if isinstance(p, str) else p.name


class _Scorer:
    def __init__(self, detector: Detector, batch_size: int):
        self.detector = detector
        self.batch_size = batch_size
        self.cache: Dict[str, float] = {}

    def __call__(self, texts: List[str]) -> List[float]:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i:i + self.batch_size]
            scores = list(self.detector(batch))
            if len(scores) != len(batch):
                raise ValueError("detector returned a different number of scores than texts")
            self.cache.update(zip(batch, (float(s) for s in scores)))
        return [self.cache[t] for t in texts]


def evaluate_detector(
    records: Iterable[Record],
    detector: Detector,
    policies: Sequence[PolicyLike] = (None, "minimal", "standard", "aggressive"),
    max_fpr: float = 0.01,
    batch_size: int = 32,
    bootstrap: int = 0,
    confusables: Confusables = DEFAULT,
) -> List[dict]:
    records = list(records)
    groups: Dict[str, List[Record]] = defaultdict(list)
    for r in records:
        groups[r.attack].append(r)
    clean_humans = [r.text for r in groups.get("none", []) if r.label == 0]
    clean_by_id = {r.id: r for r in groups.get("none", []) if r.id}
    score = _Scorer(detector, batch_size)
    sanitized: Dict[tuple, str] = {}

    def apply(texts: List[str], pol: PolicyLike) -> List[str]:
        if pol is None:
            return texts
        key_name = _policy_name(pol)
        out = []
        for t in texts:
            k = (key_name, t)
            if k not in sanitized:
                sanitized[k] = sanitize(t, pol, confusables).text
            out.append(sanitized[k])
        return out

    rows = []
    deploy_thresholds: Dict[str, float] = {}
    for attack in sorted(groups, key=lambda a: (a != "none", a)):
        group = groups[attack]
        machines = [r.text for r in group if r.label == 1]
        humans = [r.text for r in group if r.label == 0] or clean_humans
        if not machines or not humans:
            continue
        for pol in policies:
            name = _policy_name(pol)
            pos_all = score(apply(machines, pol))
            neg_all = score(apply(humans, pol))
            pos = [s for s in pos_all if s == s]  # drop nan (text too short to score)
            neg = [s for s in neg_all if s == s]
            if name not in deploy_thresholds and clean_humans:
                clean_scores = [s for s in score(apply(clean_humans, pol)) if s == s]
                deploy_thresholds[name] = threshold_at_fpr(clean_scores, max_fpr)
            thr_d = deploy_thresholds.get(name, float("nan"))
            ok = bool(pos and neg)
            tpr_g, _ = tpr_at_fpr(pos, neg, max_fpr) if ok else (float("nan"), None)
            row = {
                "attack": attack,
                "policy": name,
                "n_machine": len(pos),
                "n_human": len(neg),
                "n_unscored": len(pos_all) + len(neg_all) - len(pos) - len(neg),
                "auroc": round(auroc(pos, neg), 4) if ok else float("nan"),
                "tpr_group": round(tpr_g, 4),
                "tpr_deploy": round(sum(1 for s in pos if s > thr_d) / len(pos), 4) if ok and thr_d == thr_d else float("nan"),
                "fpr_deploy": round(sum(1 for s in neg if s > thr_d) / len(neg), 4) if ok and thr_d == thr_d else float("nan"),
                "threshold_deploy": thr_d,
            }
            pairs = [(clean_by_id[r.source_id].text, r.text) for r in group
                     if attack != "none" and r.label == 1 and r.source_id in clean_by_id]
            if pairs and thr_d == thr_d:
                clean_s = score(apply([c for c, _ in pairs], pol))
                attacked_s = score(apply([a for _, a in pairs], pol))
                both = [(c, a) for c, a in zip(clean_s, attacked_s) if c == c and a == a]
                ev = evasion_rate([c for c, _ in both], [a for _, a in both], thr_d)
                row["n_pairs"] = len(both)
                row["evasion_deploy"] = round(ev, 4) if ev == ev else ev
            if bootstrap and ok:
                lo, hi = bootstrap_ci(auroc, pos, neg, n_boot=bootstrap)
                row["auroc_ci_low"], row["auroc_ci_high"] = round(lo, 4), round(hi, 4)
            rows.append(row)
    return rows


def evaluate_scanner(records: Iterable[Record], confusables: Confusables = DEFAULT) -> List[dict]:
    """How well the scanner's risk score separates each attack from clean text."""
    records = list(records)
    cache: Dict[str, tuple] = {}

    def risk(text: str) -> tuple:
        if text not in cache:
            rep = scan(text, confusables)
            cache[text] = (rep.risk, rep.suspicious)
        return cache[text]

    clean = [risk(r.text) for r in records if r.attack == "none"]
    groups: Dict[str, List[Record]] = defaultdict(list)
    for r in records:
        if r.attack != "none":
            groups[r.attack].append(r)
    rows = []
    clean_flag = sum(1 for _, s in clean if s) / len(clean) if clean else float("nan")
    for attack in sorted(groups):
        vals = [risk(r.text) for r in groups[attack]]
        rows.append({
            "attack": attack,
            "n": len(vals),
            "auroc_vs_clean": round(auroc([v for v, _ in vals], [v for v, _ in clean]), 4) if clean else float("nan"),
            "flagged_rate": round(sum(1 for _, s in vals if s) / len(vals), 4),
            "clean_flagged_rate": round(clean_flag, 4) if clean else float("nan"),
        })
    return rows


def write_csv(rows: List[dict], path: str) -> None:
    if not rows:
        return
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
