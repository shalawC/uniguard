"""Build a small clean test set: human paragraphs vs. GPT-2 continuations.

Human text: prose paragraphs from Python's bundled language reference
(``pydoc_data.topics``), which ships with every Python install.
Machine text: GPT-2 continues the first 30 tokens of each paragraph with pure
sampling (the DetectGPT / Fast-DetectGPT protocol). Both sides are trimmed to
the same number of words.

Usage:  python experiments/gpt2_sanity/make_data.py [--n 100] [--device cuda]
"""

import argparse
import json
import os
import random
import re

import torch
from pydoc_data.topics import topics
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))


def human_paragraphs():
    paras = set()
    for key in sorted(topics):
        for block in re.split(r"\n\s*\n", topics[key]):
            lines = block.split("\n")
            if any(line.startswith((" ", "\t")) for line in lines):
                continue  # indented blocks are code or grammar
            text = " ".join(line.strip() for line in lines).strip()
            if 60 <= len(text.split()) <= 250 and ">>>" not in text:
                paras.add(text)
    paras = sorted(paras)
    random.Random(0).shuffle(paras)
    return paras


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--prompt-tokens", type=int, default=30)
    ap.add_argument("--top-k", type=int, default=0, help="0 = no top-k filtering (pure sampling)")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(HERE, "data.jsonl"))
    args = ap.parse_args()

    human = human_paragraphs()[: args.n]
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model).to(args.device).eval()

    torch.manual_seed(0)
    rows = []
    for i in range(0, len(human), 20):
        batch = human[i:i + 20]
        prompts = [tok.decode(tok(h)["input_ids"][: args.prompt_tokens]) for h in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(args.device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, top_k=args.top_k, top_p=args.top_p,
                                 temperature=args.temperature,
                                 min_new_tokens=100, max_new_tokens=170,
                                 pad_token_id=tok.eos_token_id)
        for j, (h, o) in enumerate(zip(batch, out)):
            m = " ".join(tok.decode(o, skip_special_tokens=True).split())
            n = min(len(h.split()), len(m.split()))
            pid = f"p{i + j:03d}"
            rows.append({"id": pid + "-machine", "text": " ".join(m.split()[:n]), "label": 1,
                         "attack": "none", "model": args.model, "source_id": pid})
            rows.append({"id": pid + "-human", "text": " ".join(h.split()[:n]), "label": 0,
                         "attack": "none", "model": "human", "source_id": pid})
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    words = [len(r["text"].split()) for r in rows]
    print(f"wrote {len(rows)} texts to {args.out} (words per text: min {min(words)}, "
          f"mean {sum(words) / len(words):.0f}, max {max(words)})")


if __name__ == "__main__":
    main()
