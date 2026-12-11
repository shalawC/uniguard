"""Shared helpers for the RAID v2 experiments: data, text variants, spans, score caches, GPU scores."""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from uniguard.datasets import load_jsonl  # noqa: E402
from uniguard.sanitizer import sanitize  # noqa: E402

DATA = os.environ.get("RAID_V2_DATA", os.path.join(HERE, "data"))
SCORES = os.environ.get("RAID_V2_SCORES", os.path.join(HERE, "scores"))
RESULTS = os.environ.get("RAID_V2_RESULTS", os.path.join(HERE, "results"))
ATTACKS = ("homoglyph", "zero_width_space", "whitespace")
UNICODE_ATTACKS = ("homoglyph", "zero_width_space")
POLICIES = ("raw", "minimal", "standard", "aggressive")
ZWSP = "\u200b"

# Detector families: which scores they produce, the tokenizer and content-token window they read.
FAMILIES = {
    "gpt2": {"model": "gpt2", "scores": ("loglik", "logrank", "entropy", "fast-detectgpt"), "window": 512},
    "roberta-openai": {"model": "openai-community/roberta-base-openai-detector", "scores": ("roberta-openai",),
                       "window": 510},
    "radar": {"model": "TrustSafeAI/RADAR-Vicuna-7B", "scores": ("radar",), "window": 510},
    "qwen": {"model": "Qwen/Qwen2.5-0.5B",
             "scores": ("qwen-loglik", "qwen-logrank", "qwen-entropy", "qwen-fast-detectgpt"), "window": 512},
    "binoculars": {"model": "Qwen/Qwen2.5-0.5B", "performer": "Qwen/Qwen2.5-0.5B-Instruct",
                   "scores": ("binoculars",), "window": 512},
}


def text_hash(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_data():
    """(eval records, calibration records)."""
    return load_jsonl(os.path.join(DATA, "eval.jsonl")), load_jsonl(os.path.join(DATA, "calibration.jsonl"))


def variant(text, policy, _cache={}):
    if policy == "raw":
        return text
    key = (policy, text)
    if key not in _cache:
        _cache[key] = sanitize(text, policy).text
    return _cache[key]


def visible_span(tokenizer, attacked, clean, attack, content_tokens):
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


def pairs(records):
    """{source id: {attack: record}} including 'none' for the clean source."""
    out = {}
    for r in records:
        out.setdefault(r.source_id or r.id, {})[r.attack] = r
    return out


def load_cache(family):
    path = os.path.join(SCORES, f"{family}.jsonl")
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    cache[rec["h"]] = rec
    return cache


def load_spans(family):
    path = os.path.join(SCORES, f"spans_{family}.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------- GPU scores (torch)

def white_box_torch(logits, ids, chunk=128):
    """loglik, logrank, entropy and white-box Fast-DetectGPT from one model's logits, on the logits' device.

    Same quantities as ``uniguard.zeroshot.white_box_scores`` (log-softmax in float32,
    sums in float64), computed in chunks of positions to bound GPU memory. Also
    returns per-position terms for token-level analyses when ``ids`` is given.
    """
    import torch

    t = logits.shape[0]
    if t < 2:
        raise ValueError("need at least two tokens to score a text")
    ll, ranks, mean, var = [], [], [], []
    for a in range(0, t - 1, chunk):
        b = min(a + chunk, t - 1)
        lp = torch.log_softmax(logits[a:b].float(), dim=-1)
        tgt = ids[a + 1:b + 1]
        l = lp.gather(1, tgt[:, None])[:, 0]
        p = lp.exp()
        m = (p * lp).sum(-1)
        ll.append(l)
        ranks.append((lp > l[:, None]).sum(-1) + 1)
        mean.append(m)
        var.append((p * lp * lp).sum(-1) - m * m)
    ll, ranks, mean, var = (torch.cat(x) for x in (ll, ranks, mean, var))
    lld, meand, vard = ll.double(), mean.double(), var.double()
    return {
        "loglik": float(lld.mean()),
        "logrank": -float(torch.log(ranks.double()).mean()),
        "entropy": float(meand.mean()),
        "fast-detectgpt": float((lld.sum() - meand.sum()) / torch.sqrt(vard.sum())),
    }, {"ll": ll, "rank": ranks, "mean": mean, "var": var}


def binoculars_torch(observer_logits, performer_logits, ids, chunk=128):
    """Raw Binoculars score (lower = machine), as ``uniguard.zeroshot.binoculars``."""
    import torch

    t = observer_logits.shape[0]
    if t < 2:
        raise ValueError("need at least two tokens to score a text")
    ppl_terms, x_terms = [], []
    for a in range(0, t, chunk):
        b = min(a + chunk, t)
        lpp = torch.log_softmax(performer_logits[a:b].float(), dim=-1)
        pobs = torch.softmax(observer_logits[a:b].float(), dim=-1)
        x_terms.append(-(pobs * lpp).sum(-1))
        rows = torch.arange(a, min(b, t - 1), device=lpp.device)
        if len(rows):
            ppl_terms.append(-lpp[rows - a].gather(1, ids[rows + 1][:, None])[:, 0])
    ppl = torch.cat(ppl_terms).double().mean()
    x_ppl = torch.cat(x_terms).double().mean()
    return float(ppl / x_ppl)
