"""Score every distinct text the RAID v2 analyses need with one detector family.

Texts: every evaluation and calibration text, raw and after each sanitization
policy, plus the truncation-control texts (each clean text cut to the visible
span its own attacked version had inside this family's token window). Scores
are cached per text (SHA-1) in ``scores/<family>.jsonl``, so re-running only
scores what is missing (new data, new policies).

Families (see ``common.FAMILIES``):
  gpt2            GPT-2 124M, float32: loglik, logrank, entropy, white-box Fast-DetectGPT
  roberta-openai  OpenAI RoBERTa-base GPT-2 output detector, float32: P("Fake")
  radar           RADAR-Vicuna-7B (RoBERTa-large), float32: P(AI-generated)
  qwen            Qwen2.5-0.5B (bfloat16 weights, float32 compute): loglik, logrank, entropy,
                  white-box Fast-DetectGPT
  binoculars      Binoculars with Qwen2.5-0.5B (observer) and Qwen2.5-0.5B-Instruct (performer), same precision

Usage:
    python -I experiments/raid_v2/score_texts.py --family gpt2 [--device cuda]
"""

import argparse
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import (FAMILIES, POLICIES, SCORES, UNICODE_ATTACKS, binoculars_torch, load_cache,  # noqa: E402
                    load_data, pairs, text_hash, variant, visible_span, white_box_torch)

# RADAR's config has no label names. The authors' demo (Hugging Face Space TrustSafeAI/RADAR-AI-Text-Detector,
# app.py) reads "AI-generated" as F.log_softmax(logits, -1)[:, 0].exp(), so index 0 is the AI-generated label.
RADAR_AI_INDEX = 0


def needed_texts(family, tokenizer):
    window = FAMILIES[family]["window"]
    evals, calib = load_data()
    texts = {}
    for r in list(evals) + list(calib):
        for pol in POLICIES:
            t = variant(r.text, pol)
            texts[text_hash(t)] = t
    spans = {}
    for sid, versions in pairs(evals).items():
        clean = versions["none"].text
        for attack in UNICODE_ATTACKS:
            if attack in versions:
                n = visible_span(tokenizer, versions[attack].text, clean, attack, window)
                spans[f"{sid}|{attack}"] = n
                texts[text_hash(clean[:n])] = clean[:n]
    os.makedirs(SCORES, exist_ok=True)
    with open(os.path.join(SCORES, f"spans_{family}.json"), "w", encoding="utf-8") as fh:
        json.dump(spans, fh)
    return texts


def fp32_compute(model):
    """Keep the weights in their stored dtype (Qwen2.5 ships bfloat16) but run every layer in float32.

    On the GTX 1650 Ti, float16 matrix products are about five times slower than float32, and two float32
    Qwen2.5-0.5B models do not fit in 4 GB. Upcasting bfloat16 to float32 is exact, so this matches a
    float32 model (checked by ``check_fp32_compute``) at half the memory.
    """
    import torch
    import torch.nn.functional as F

    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            def linear(x, mod=mod):
                b = mod.bias.float() if mod.bias is not None else None
                return F.linear(x.float(), mod.weight.float(), b)
            mod.forward = linear
        elif isinstance(mod, torch.nn.Embedding):
            def embed(ids, mod=mod):
                return F.embedding(ids, mod.weight).float()
            mod.forward = embed
    return model


def check_fp32_compute(scorer, texts):
    """The bfloat16-stored, float32-computed model must match a float32 model."""
    import torch
    import transformers

    ref = transformers.AutoModelForCausalLM.from_pretrained(scorer.name, dtype=torch.float32).to(scorer.device).eval()
    for t in texts:
        ids = scorer.tok(t, truncation=True, max_length=scorer.window, return_tensors="pt")["input_ids"][0]
        ids = ids.to(scorer.device)
        a = scorer.logits(scorer.model, ids)
        with torch.no_grad():
            b = ref(input_ids=ids[None]).logits[0]
        sa, _ = white_box_torch(a, ids)
        sb, _ = white_box_torch(b, ids)
        worst = max(abs(sa[k] - sb[k]) for k in sa)
        assert worst < 1e-3, (sa, sb)
        print(f"  float32-compute vs float32 model: logits within {float((a - b).abs().max()):.1e}, "
              f"scores within {worst:.1e}", flush=True)
    del ref
    torch.cuda.empty_cache()


def binoculars_chunked(observer, performer, ids, chunk=128):
    """Raw Binoculars score from hidden states, projecting to the vocabulary 128 positions at a time.

    Same quantity as ``common.binoculars_torch`` on full logits, without holding two [T, 151936] float32
    logit matrices on a 4 GB GPU.
    """
    import torch

    t = len(ids)
    if t < 2:
        raise ValueError("need at least two tokens to score a text")
    with torch.no_grad():
        h_obs = observer.model(input_ids=ids[None]).last_hidden_state[0]
        h_perf = performer.model(input_ids=ids[None]).last_hidden_state[0]
        ppl_terms, x_terms = [], []
        for a in range(0, t, chunk):
            b = min(a + chunk, t)
            lpp = torch.log_softmax(performer.lm_head(h_perf[a:b]).float(), dim=-1)
            pobs = torch.softmax(observer.lm_head(h_obs[a:b]).float(), dim=-1)
            if not (torch.isfinite(lpp).all() and torch.isfinite(pobs).all()):
                raise FloatingPointError("non-finite logits")
            x_terms.append(-(pobs * lpp).sum(-1))
            rows = torch.arange(a, min(b, t - 1), device=lpp.device)
            if len(rows):
                ppl_terms.append(-lpp[rows - a].gather(1, ids[rows + 1][:, None])[:, 0])
            del lpp, pobs
    return float(torch.cat(ppl_terms).double().mean() / torch.cat(x_terms).double().mean())


def check_binoculars(scorer, texts):
    """Chunked Binoculars must match the full-logit implementation and uniguard.zeroshot (NumPy)."""
    from uniguard import zeroshot

    for t in texts:
        ids = scorer.tok(t, truncation=True, max_length=128, return_tensors="pt")["input_ids"][0].to(scorer.device)
        got = binoculars_chunked(scorer.model, scorer.performer, ids, chunk=32)
        obs, perf = scorer.logits(scorer.model, ids), scorer.logits(scorer.performer, ids)
        full = binoculars_torch(obs, perf, ids)
        ref = zeroshot.binoculars(obs.float().cpu().numpy(), perf.float().cpu().numpy(), ids.cpu().numpy())
        assert abs(got - full) < 1e-5 and abs(got - ref) < 1e-4, (got, full, ref)
        print(f"  chunked Binoculars {got:.6f} = full {full:.6f} = NumPy {ref:.6f}", flush=True)


class CausalScorer:
    def __init__(self, family, device):
        import torch
        import transformers

        self.torch, self.family, self.device = torch, family, device
        cfg = FAMILIES[family]
        self.name = cfg["model"]
        self.tok = transformers.AutoTokenizer.from_pretrained(cfg["model"])
        if family == "gpt2":
            self.dtype = "float32"
            self.model = transformers.AutoModelForCausalLM.from_pretrained(
                cfg["model"], dtype=torch.float32).to(device).eval()
        else:
            self.dtype = "bfloat16 weights, float32 compute"
            self.model = fp32_compute(transformers.AutoModelForCausalLM.from_pretrained(
                cfg["model"], dtype=torch.bfloat16).to(device).eval())
        self.performer = None
        if cfg.get("performer"):
            ptok = transformers.AutoTokenizer.from_pretrained(cfg["performer"])
            assert ptok.get_vocab() == self.tok.get_vocab(), "observer and performer tokenizers differ"
            self.performer = fp32_compute(transformers.AutoModelForCausalLM.from_pretrained(
                cfg["performer"], dtype=torch.bfloat16).to(device).eval())
        self.window = cfg["window"]

    def logits(self, model, ids):
        with self.torch.no_grad():
            out = model(input_ids=ids[None]).logits[0]
        if not self.torch.isfinite(out).all():
            raise FloatingPointError("non-finite logits")
        return out

    def __call__(self, text):
        enc = self.tok(text, truncation=True, max_length=self.window, return_tensors="pt")
        ids = enc["input_ids"][0].to(self.device)
        if len(ids) < 2:
            return {"n_tok": int(len(ids)), "s": None}
        if self.family == "binoculars":
            raw = binoculars_chunked(self.model, self.performer, ids)
            # negated so that higher = machine, like every other score here
            return {"n_tok": int(len(ids)), "s": {"binoculars": -raw, "binoculars_raw": raw}}
        scores, _ = white_box_torch(self.logits(self.model, ids), ids)
        if self.family == "qwen":
            scores = {f"qwen-{k}": v for k, v in scores.items()}
        return {"n_tok": int(len(ids)), "s": scores}


class ClassifierScorer:
    def __init__(self, family, device):
        import torch
        import transformers

        self.torch, self.family, self.device = torch, family, device
        cfg = FAMILIES[family]
        self.tok = transformers.AutoTokenizer.from_pretrained(cfg["model"])
        self.model = transformers.AutoModelForSequenceClassification.from_pretrained(cfg["model"]).to(device).eval()
        self.dtype = "float32"
        labels = {int(i): str(l) for i, l in self.model.config.id2label.items()}
        if family == "roberta-openai":
            self.index = next(i for i, l in labels.items() if l.lower() == "fake")
        else:
            self.index = RADAR_AI_INDEX
        self.labels = labels
        self.window = cfg["window"]

    def __call__(self, text):
        enc = self.tok(text, truncation=True, max_length=self.window + 2, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.no_grad():
            logits = self.model(**enc).logits[0].float()
        probs = self.torch.softmax(logits, dim=-1)
        return {"n_tok": int(enc["input_ids"].shape[1]), "s": {self.family: float(probs[self.index]),
                                                              f"{self.family}_logit_margin": float(
                                                                  logits[self.index] - logits[1 - self.index])}}


def check_against_numpy(scorer, texts):
    """GPT-2 only: the GPU scores must match uniguard.zeroshot's NumPy implementation."""
    from uniguard import zeroshot

    for t in texts:
        enc = scorer.tok(t, truncation=True, max_length=scorer.window, return_tensors="pt")
        ids = enc["input_ids"][0].to(scorer.device)
        lg = scorer.logits(scorer.model, ids)
        ref = zeroshot.white_box_scores(lg.float().cpu().numpy(), ids.cpu().numpy())
        got, _ = white_box_torch(lg, ids)
        worst = max(abs(ref[k] - got[k]) for k in ref)
        assert worst < 1e-3, (ref, got)
        print(f"  GPU vs NumPy scores agree within {worst:.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    started = time.time()

    scorer = (ClassifierScorer if args.family in ("roberta-openai", "radar") else CausalScorer)(args.family, args.device)
    texts = needed_texts(args.family, scorer.tok)
    cache = load_cache(args.family)
    todo = [(h, t) for h, t in texts.items() if h not in cache]
    print(f"{args.family}: {len(texts)} distinct texts, {len(todo)} to score on {args.device} "
          f"({scorer.dtype}); spans in {time.time() - started:.0f}s", flush=True)
    sample = [t for _, t in todo[:3]] or [t for t in list(texts.values())[:3]]
    if args.family == "gpt2":
        check_against_numpy(scorer, sample)
    elif args.family == "qwen":
        check_fp32_compute(scorer, sample[:2])
    elif args.family == "binoculars":
        check_binoculars(scorer, sample[:3])
    path = os.path.join(SCORES, f"{args.family}.jsonl")
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as fh:
        for k, (h, t) in enumerate(todo, 1):
            rec = {"h": h, **scorer(t)}
            fh.write(json.dumps(rec) + "\n")
            if k % 200 == 0:
                fh.flush()
                rate = (time.time() - t0) / k
                print(f"  {k}/{len(todo)} scored, {rate * 1000:.0f} ms/text, "
                      f"~{rate * (len(todo) - k) / 60:.0f} min left", flush=True)
    import torch
    import transformers
    info = {"family": args.family, "model": FAMILIES[args.family]["model"],
            "performer": FAMILIES[args.family].get("performer"), "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
            "dtype": scorer.dtype, "window_content_tokens": FAMILIES[args.family]["window"],
            "distinct_texts": len(texts), "scored_this_run": len(todo),
            "seconds_this_run": round(time.time() - started), "python": platform.python_version(),
            "torch": torch.__version__, "transformers": transformers.__version__}
    if hasattr(scorer, "labels"):
        info["labels"] = scorer.labels
        info["machine_label_index"] = scorer.index
    with open(os.path.join(SCORES, f"run_info_{args.family}.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
