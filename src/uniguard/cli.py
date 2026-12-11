"""Command-line interface: ``python -m uniguard <command> ...``."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from typing import List, Optional

from .collateral import compare_policies
from .confusables import DEFAULT, load_confusables
from .datasets import load_jsonl, load_raid_csv, load_text_documents
from .evaluate import evaluate_detector, evaluate_scanner, write_csv
from .sanitizer import POLICIES, sanitize
from .scanner import scan


def _read(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _load_records(args):
    if args.data.endswith(".jsonl"):
        return load_jsonl(args.data)
    return list(load_raid_csv(args.data, attacks=args.attacks, domains=args.domains, limit=args.limit))


def _load_detector(args):
    spec = args.detector
    if ":" in spec:
        module, _, attr = spec.partition(":")
        return getattr(importlib.import_module(module), attr)
    from .detectors import build

    return build(spec, args.model, args.ref_model, args.device, args.max_tokens, args.dtype)


def _print_rows(rows: List[dict]) -> None:
    if not rows:
        print("(no rows)")
        return
    keys = list(rows[0])
    print("\t".join(keys))
    for r in rows:
        print("\t".join(str(r.get(k, "")) for k in keys))


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser(prog="uniguard", description=__doc__)
    ap.add_argument("--confusables", help="path to the official UTS #39 confusables.txt")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scan", help="report hidden and look-alike characters in a text file")
    p.add_argument("file", help="UTF-8 text file, or - for stdin")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("sanitize", help="write a sanitized copy of a text file")
    p.add_argument("file")
    p.add_argument("--policy", choices=sorted(POLICIES), default="standard")
    p.add_argument("-o", "--output", help="output file (default: stdout)")
    p.add_argument("--log", action="store_true", help="print each change to stderr")

    p = sub.add_parser("collateral", help="measure how much each policy changes clean text")
    p.add_argument("file", help="clean documents, one per line or blank-line separated")
    p.add_argument("--split", choices=["line", "blank-line"], default="blank-line")
    p.add_argument("--policies", nargs="+", default=["minimal", "standard", "aggressive"])
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("tokens", help="token counts before and after sanitizing (tokenizer fragmentation)")
    p.add_argument("file", help="documents, one per line or blank-line separated")
    p.add_argument("--model", default="gpt2", help="Hugging Face tokenizer to use")
    p.add_argument("--policy", choices=sorted(POLICIES), default="standard")
    p.add_argument("--split", choices=["line", "blank-line"], default="blank-line")

    p = sub.add_parser("ui", help="open the web interface in your browser (served on this computer)")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this computer only)")
    p.add_argument("--port", type=int, default=8765, help="port (a free one is used if it is taken)")
    p.add_argument("--no-browser", action="store_true", help="print the address instead of opening a browser")

    for name, helptext in (("scan-eval", "scanner risk score vs. clean text, per attack"),
                           ("eval", "detector AUROC/TPR per attack and policy")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("data", help="RAID-style CSV or a .jsonl file")
        p.add_argument("--attacks", nargs="+")
        p.add_argument("--domains", nargs="+")
        p.add_argument("--limit", type=int)
        p.add_argument("-o", "--output", help="write rows to this CSV")
        if name == "eval":
            p.add_argument("--detector", required=True,
                           help="built-in name (loglik, logrank, entropy, fast-detectgpt, binoculars, "
                                "classifier) or a callable as 'module:function'")
            p.add_argument("--model", help="scoring model, Binoculars performer, or classifier")
            p.add_argument("--ref-model", help="Fast-DetectGPT reference model or Binoculars observer")
            p.add_argument("--device", help="cpu, cuda, cuda:1, ... (default: cuda if available)")
            p.add_argument("--max-tokens", type=int, default=512)
            p.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto",
                           help="model precision (auto: bfloat16 on Ampere+ GPUs, else float32)")
            p.add_argument("--policies", nargs="+", default=["raw", "minimal", "standard", "aggressive"])
            p.add_argument("--max-fpr", type=float, default=0.01)
            p.add_argument("--batch-size", type=int, default=32)
            p.add_argument("--bootstrap", type=int, default=0, help="bootstrap resamples for AUROC CIs")

    args = ap.parse_args(argv)
    conf = load_confusables(args.confusables) if args.confusables else DEFAULT

    if args.cmd == "scan":
        rep = scan(_read(args.file), conf)
        if args.json:
            print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"length={rep.length} risk={rep.risk} max_severity={rep.max_severity} suspicious={rep.suspicious}")
            print(f"flagged: {rep.counts}  accepted as legitimate: {rep.legit_counts}")
            for f in rep.findings:
                print(f"  @{f.index:<7} {f.severity:<6} {f.kind:<22} x{f.length:<4} {' '.join(f.codepoints)}  {f.detail}")
        return 1 if rep.suspicious else 0

    if args.cmd == "sanitize":
        res = sanitize(_read(args.file), args.policy, conf)
        if args.output:
            with open(args.output, "w", encoding="utf-8", newline="") as fh:
                fh.write(res.text)
        else:
            sys.stdout.write(res.text)
        if args.log:
            for c in res.changes:
                print(f"{c.stage}:{c.index} {c.rule} {ascii(c.original)} -> {ascii(c.replacement)}", file=sys.stderr)
        print(f"[{res.policy}] {len(res.changes)} changes: {dict(res.rule_counts())}", file=sys.stderr)
        return 0

    if args.cmd == "collateral":
        docs = load_text_documents(args.file, args.split)
        reports = compare_policies(docs, args.policies, conf)
        if args.json:
            print(json.dumps([r.to_dict() for r in reports], ensure_ascii=False, indent=2))
        else:
            for r in reports:
                print(f"{r.policy:<11} docs changed {r.documents_changed}/{r.documents} "
                      f"({100 * r.doc_change_rate:.1f}%), {r.changes_per_1k_chars:.2f} changes per 1k chars, "
                      f"by rule: {dict(r.by_rule)}")
        return 0

    if args.cmd == "tokens":
        from .detectors import HFTokenizer, token_inflation

        docs = load_text_documents(args.file, args.split)
        pairs = token_inflation(HFTokenizer(args.model), docs, args.policy)
        print("doc\traw_tokens\tsanitized_tokens\tratio")
        for i, (a, b) in enumerate(pairs):
            print(f"{i}\t{a}\t{b}\t{a / b if b else float('nan'):.3f}")
        ta, tb = sum(a for a, _ in pairs), sum(b for _, b in pairs)
        print(f"total\t{ta}\t{tb}\t{ta / tb if tb else float('nan'):.3f}")
        return 0

    if args.cmd == "ui":
        from .web import serve

        serve(args.host, args.port, open_browser=not args.no_browser, confusables=conf)
        return 0

    records = _load_records(args)
    if args.cmd == "scan-eval":
        rows = evaluate_scanner(records, conf)
    else:
        policies = [None if p == "raw" else p for p in args.policies]
        rows = evaluate_detector(records, _load_detector(args), policies,
                                 args.max_fpr, args.batch_size, args.bootstrap, conf)
    if args.output:
        write_csv(rows, args.output)
    _print_rows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
