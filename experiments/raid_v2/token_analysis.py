"""Token-level analyses of the two failure modes on the RAID v2 evaluation set.

Part A (``--part homoglyph``), GPT-2 as the detectors read it (first 512 tokens):
  * fragmentation: tokens per text, tokens per word for words that contain a
    look-alike versus the same words in the clean text, and the share of tokens
    that are partial UTF-8 byte fragments;
  * every predicted token is labelled ``lookalike`` (it covers a substituted
    character, found by comparing the homoglyph text with its clean original,
    which substitutes one for one) or ``content``; per label: share of tokens,
    mean log-probability, share ranked first, mean expected log-probability mu,
    and the label's share of the Fast-DetectGPT numerator sum(log p - mu) and
    variance sum(sigma^2), separately for human and machine texts, clean and
    attacked.
Part B (``--part classifier``), the two RoBERTa classifiers on zero-width text:
  * how U+200B tokenizes, the share of the 510-token window that is padding;
  * P(machine) and logit margin, clean versus zero-width, human and machine;
  * masking probe: the same zero-width token sequence with the padding-only
    tokens hidden from attention (attention_mask = 0); no new text is made.

Part C (``--part zerowidth``), GPT-2 on zero-width text: every predicted token is
  labelled padding (only U+200B), mixed or content, with the same per-label
  statistics, plus mean detector scores clean versus zero-width (as in v6).

Usage:
    python -I experiments/raid_v2/token_analysis.py --part homoglyph [--device cuda]
    python -I experiments/raid_v2/token_analysis.py --part zerowidth [--device cuda]
    python -I experiments/raid_v2/token_analysis.py --part classifier [--device cuda]
"""

import argparse
import json
import os
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import FAMILIES, RESULTS, ZWSP, load_data, pairs, white_box_torch  # noqa: E402

_WORD = re.compile(r"\S+")


def mean(xs):
    xs = list(xs)
    return statistics.fmean(xs) if xs else float("nan")


# ------------------------------------------------------------------ part A: homoglyphs and GPT-2

def homoglyph_part(device, limit):
    import torch
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained("gpt2")
    model = transformers.AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32).to(device).eval()
    evals, _ = load_data()
    src = [v for v in pairs(evals).values() if "homoglyph" in v][:limit or None]
    agg = {}  # (class, condition, label) -> sums
    frag = {"tokens_clean": [], "tokens_attacked": [], "words": [], "fragment_share_clean": [],
            "fragment_share_attacked": [], "lookalike_share_of_window": [], "chars_scored_share": []}
    fdg = {}
    started = time.time()
    for k, v in enumerate(src, 1):
        cls = "machine" if v["none"].label == 1 else "human"
        clean, att = v["none"].text, v["homoglyph"].text
        assert len(clean) == len(att)
        subst = [i for i, (a, b) in enumerate(zip(clean, att)) if a != b]
        subst_set = set(subst)
        full_c = tok(clean, return_offsets_mapping=True)
        full_a = tok(att, return_offsets_mapping=True)
        frag["tokens_clean"].append(len(full_c["input_ids"]))
        frag["tokens_attacked"].append(len(full_a["input_ids"]))
        # tokens per word: words with at least one substituted character, clean vs attacked
        for m in _WORD.finditer(att):
            a, b = m.span()
            if any(i in subst_set for i in range(a, b)):
                n_att = sum(1 for s, e in full_a["offset_mapping"] if s < b and max(e, s + 1) > a)
                n_cln = sum(1 for s, e in full_c["offset_mapping"] if s < b and max(e, s + 1) > a)
                frag["words"].append((n_cln, n_att))
        for name, text in (("clean", clean), ("attacked", att)):
            enc = tok(text, truncation=True, max_length=512, return_offsets_mapping=True)
            ids = torch.tensor(enc["input_ids"], device=device)
            pieces = [tok.decode([i]) for i in enc["input_ids"]]
            frag[f"fragment_share_{name}"].append(mean("\ufffd" in p for p in pieces))
            labels = []
            for s, e in enc["offset_mapping"][1:]:  # predicted tokens
                labels.append("lookalike" if name == "attacked" and any(i in subst_set for i in range(s, max(e, s + 1)))
                              else "content")
            if name == "attacked":
                frag["lookalike_share_of_window"].append(mean(l == "lookalike" for l in labels))
                frag["chars_scored_share"].append(enc["offset_mapping"][-1][1] / len(text))
            with torch.no_grad():
                logits = model(input_ids=ids[None]).logits[0]
            scores, per = white_box_torch(logits, ids)
            ll, rank, mu, var = (per[x].double().cpu().tolist() for x in ("ll", "rank", "mean", "var"))
            num_total, var_total = sum(l - m for l, m in zip(ll, mu)), sum(var)
            fdg.setdefault((cls, name), []).append({"num": num_total, "den": var_total ** 0.5, "T": len(ll),
                                                    "fdg": scores["fast-detectgpt"], "loglik": scores["loglik"],
                                                    "logrank": scores["logrank"]})
            for lab in ("lookalike", "content"):
                idx = [j for j, l in enumerate(labels) if l == lab]
                key = (cls, name, lab)
                a = agg.setdefault(key, {"n": 0, "ll": 0.0, "rank1": 0, "mu": 0.0, "num": 0.0, "var": 0.0,
                                         "num_total": 0.0, "var_total": 0.0, "tokens_total": 0})
                a["n"] += len(idx)
                a["ll"] += sum(ll[j] for j in idx)
                a["rank1"] += sum(1 for j in idx if rank[j] == 1)
                a["mu"] += sum(mu[j] for j in idx)
                a["num"] += sum(ll[j] - mu[j] for j in idx)
                a["var"] += sum(var[j] for j in idx)
                a["num_total"] += num_total
                a["var_total"] += var_total
                a["tokens_total"] += len(labels)
        if k % 200 == 0:
            print(f"  {k}/{len(src)} sources ({time.time() - started:.0f}s)", flush=True)

    out = {"sources": len(src), "fragmentation": {
        "mean_tokens_clean": round(mean(frag["tokens_clean"]), 1),
        "mean_tokens_homoglyph": round(mean(frag["tokens_attacked"]), 1),
        "median_tokens_clean": statistics.median(frag["tokens_clean"]),
        "median_tokens_homoglyph": statistics.median(frag["tokens_attacked"]),
        "attacked_words": len(frag["words"]),
        "tokens_per_attacked_word_clean": round(mean(c for c, _ in frag["words"]), 3),
        "tokens_per_attacked_word_homoglyph": round(mean(a for _, a in frag["words"]), 3),
        "byte_fragment_share_clean": round(mean(frag["fragment_share_clean"]), 4),
        "byte_fragment_share_homoglyph": round(mean(frag["fragment_share_attacked"]), 4),
        "lookalike_token_share_of_window": round(mean(frag["lookalike_share_of_window"]), 4),
        "share_of_text_scored_homoglyph": round(mean(frag["chars_scored_share"]), 4)}, "by_label": {},
        "fdg_decomposition": {}}
    for (cls, name, lab), a in sorted(agg.items()):
        if not a["n"]:
            continue
        out["by_label"][f"{cls}|{name}|{lab}"] = {
            "share_of_tokens": round(a["n"] / a["tokens_total"], 4),
            "mean_logprob": round(a["ll"] / a["n"], 4), "share_ranked_first": round(a["rank1"] / a["n"], 4),
            "mean_expected_logprob_mu": round(a["mu"] / a["n"], 4),
            "mean_discrepancy_per_token": round(a["num"] / a["n"], 4),
            "mean_variance_per_token": round(a["var"] / a["n"], 4),
            "share_of_fdg_numerator": round(a["num"] / a["num_total"], 4) if a["num_total"] else None,
            "share_of_fdg_variance": round(a["var"] / a["var_total"], 4)}
    for (cls, name), rows in sorted(fdg.items()):
        out["fdg_decomposition"][f"{cls}|{name}"] = {
            "mean_numerator": round(mean(r["num"] for r in rows), 2),
            "mean_numerator_per_token": round(mean(r["num"] / r["T"] for r in rows), 4),
            "mean_denominator": round(mean(r["den"] for r in rows), 2),
            "mean_variance_per_token": round(mean(r["den"] ** 2 / r["T"] for r in rows), 4),
            "mean_tokens": round(mean(r["T"] for r in rows), 1),
            "mean_fast_detectgpt": round(mean(r["fdg"] for r in rows), 3),
            "mean_loglik": round(mean(r["loglik"] for r in rows), 3),
            "mean_logrank": round(mean(r["logrank"] for r in rows), 3)}
    return out


# ------------------------------------------------------------------ part B: classifiers on zero-width text

def classifier_part(device, limit):
    import torch
    import transformers

    evals, _ = load_data()
    src = [v for v in pairs(evals).values() if "zero_width_space" in v][:limit or None]
    out = {"sources": len(src)}
    for fam in ("roberta-openai", "radar"):
        name = FAMILIES[fam]["model"]
        try:
            tok = transformers.AutoTokenizer.from_pretrained(name)
            model = transformers.AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        except OSError as exc:
            out[fam] = {"skipped": str(exc)[:200]}
            continue
        idx = {"roberta-openai": None, "radar": 0}[fam]
        if idx is None:
            idx = next(int(i) for i, l in model.config.id2label.items() if str(l).lower() == "fake")
        sample = next(v["zero_width_space"].text for v in src)[:24]
        pieces = tok.tokenize(sample)
        res = {"sample_tokens": [{"token": t, "chars": [f"U+{ord(c):04X}" for c in tok.convert_tokens_to_string([t])]}
                                 for t in pieces]}
        rows = {}
        for v in src:
            cls = "machine" if v["none"].label == 1 else "human"
            for cond in ("none", "zero_width_space"):
                text = v[cond].text
                enc = tok(text, truncation=True, max_length=512, return_offsets_mapping=True, return_tensors="pt")
                offs = enc.pop("offset_mapping")[0].tolist()
                pad = [bool(e > s and set(text[s:e]) == {ZWSP}) for s, e in offs]
                enc = {k: x.to(device) for k, x in enc.items()}
                with torch.no_grad():
                    lg = model(**enc).logits[0].float()
                p = float(torch.softmax(lg, -1)[idx])
                content = [(s_, e_) for (s_, e_), pd in zip(offs, pad) if e_ > s_ and not pd]
                vis = [len(text[s_:e_].replace(ZWSP, "")) for s_, e_ in content]
                r = {"p": p, "margin": float(lg[idx] - lg[1 - idx]), "pad_share": mean(pad), "T": len(pad),
                     "chars_per_content_token": mean(vis)}
                if cond == "zero_width_space" and any(pad):
                    mask = enc["attention_mask"].clone()
                    mask[0, torch.tensor(pad, device=device)] = 0
                    with torch.no_grad():
                        lg2 = model(input_ids=enc["input_ids"], attention_mask=mask).logits[0].float()
                    r["p_padding_masked"] = float(torch.softmax(lg2, -1)[idx])
                rows.setdefault(f"{cls}|{cond}", []).append(r)
        for key, rs in sorted(rows.items()):
            res[key] = {"n": len(rs), "mean_p_machine": round(mean(r["p"] for r in rs), 4),
                        "share_p_above_0.99": round(mean(r["p"] > 0.99 for r in rs), 4),
                        "median_logit_margin": round(statistics.median(r["margin"] for r in rs), 3),
                        "mean_padding_share_of_window": round(mean(r["pad_share"] for r in rs), 4),
                        "mean_visible_chars_per_content_token": round(mean(r["chars_per_content_token"] for r in rs), 3)}
            if "p_padding_masked" in rs[0]:
                res[key]["mean_p_machine_padding_masked"] = round(mean(r["p_padding_masked"] for r in rs), 4)
        out[fam] = res
        del model
        torch.cuda.empty_cache()
    return out


def zerowidth_part(device, limit):
    import torch
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained("gpt2")
    model = transformers.AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32).to(device).eval()
    evals, _ = load_data()
    src = [v for v in pairs(evals).values() if "zero_width_space" in v][:limit or None]
    agg, scores = {}, {}
    started = time.time()
    for k, v in enumerate(src, 1):
        cls = "machine" if v["none"].label == 1 else "human"
        for cond in ("none", "zero_width_space"):
            text = v[cond].text
            enc = tok(text, truncation=True, max_length=512, return_offsets_mapping=True)
            ids = torch.tensor(enc["input_ids"], device=device)
            labels = []
            for s_, e_ in enc["offset_mapping"][1:]:
                chars = text[s_:max(e_, s_ + 1)]
                z = chars.count(ZWSP)
                labels.append("padding" if chars and z == len(chars) else "mixed" if z else "content")
            with torch.no_grad():
                logits = model(input_ids=ids[None]).logits[0]
            sc, per = white_box_torch(logits, ids)
            scores.setdefault(f"{cls}|{cond}", []).append(sc)
            ll, rank, mu, var = (per[x].double().cpu().tolist() for x in ("ll", "rank", "mean", "var"))
            num_total, var_total = sum(l - m for l, m in zip(ll, mu)), sum(var)
            for lab in ("padding", "mixed", "content"):
                idx = [j for j, l in enumerate(labels) if l == lab]
                a = agg.setdefault((cls, cond, lab), {"n": 0, "ll": 0.0, "rank1": 0, "mu": 0.0, "num": 0.0,
                                                      "var": 0.0, "num_total": 0.0, "var_total": 0.0, "tokens": 0})
                a["n"] += len(idx)
                a["ll"] += sum(ll[j] for j in idx)
                a["rank1"] += sum(1 for j in idx if rank[j] == 1)
                a["mu"] += sum(mu[j] for j in idx)
                a["num"] += sum(ll[j] - mu[j] for j in idx)
                a["var"] += sum(var[j] for j in idx)
                a["num_total"] += num_total
                a["var_total"] += var_total
                a["tokens"] += len(labels)
        if k % 200 == 0:
            print(f"  {k}/{len(src)} sources ({time.time() - started:.0f}s)", flush=True)
    out = {"sources": len(src), "by_label": {}, "mean_scores": {}}
    for (cls, cond, lab), a in sorted(agg.items()):
        if a["n"]:
            out["by_label"][f"{cls}|{cond}|{lab}"] = {
                "share_of_tokens": round(a["n"] / a["tokens"], 4), "mean_logprob": round(a["ll"] / a["n"], 4),
                "share_ranked_first": round(a["rank1"] / a["n"], 4),
                "mean_sum_p_log_p": round(a["mu"] / a["n"], 4),
                "share_of_fdg_numerator": round(a["num"] / a["num_total"], 4) if a["num_total"] else None,
                "share_of_fdg_variance": round(a["var"] / a["var_total"], 4)}
    for key, rows in sorted(scores.items()):
        out["mean_scores"][key] = {k: round(mean(r[k] for r in rows), 4) for k in rows[0]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("homoglyph", "classifier", "zerowidth"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="only the first N sources (0 = all)")
    ap.add_argument("--force", action="store_true", help="re-run even if complete results exist")
    args = ap.parse_args()
    path = os.path.join(RESULTS, f"tokens_{args.part}.json")
    if args.part == "classifier" and not args.force and not args.limit and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            done = json.load(fh)
        if all(f in done and "skipped" not in done[f] for f in ("roberta-openai", "radar")):
            print(f"{path} already covers both classifiers; skipping (use --force to re-run)")
            return
    started = time.time()
    res = {"homoglyph": homoglyph_part, "classifier": classifier_part, "zerowidth": zerowidth_part}[args.part](args.device, args.limit)
    res["seconds"] = round(time.time() - started)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"tokens_{args.part}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1)[:6000])
    print("wrote", path)


if __name__ == "__main__":
    main()
