"""Rewrite non-ASCII characters in Python sources as ASCII escape sequences.

Source code that embeds invisible or bidi characters is hard to review and can
display differently from what runs ("Trojan Source"). This tool replaces every
non-ASCII character inside string literals and comments with an escape
sequence, which leaves runtime behavior unchanged. Raw strings and anything
outside strings and comments are reported, not changed.

Usage:  python tools/escape_non_ascii.py [--check] PATH [PATH ...]
"""

import argparse
import io
import pathlib
import sys
import tokenize

BACKSLASH = chr(92)


def escape(ch):
    o = ord(ch)
    return BACKSLASH + ("u%04x" % o if o < 0x10000 else "U%08x" % o)


def rewrite(src):
    """Return (new_source, number_of_characters_escaped, problems)."""
    lines = io.StringIO(src).readlines()  # split exactly like tokenize (str.splitlines also splits at U+2028)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    out, last, count, problems = [], 0, 0, []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        start = offsets[tok.start[0] - 1] + tok.start[1]
        end = offsets[tok.end[0] - 1] + tok.end[1]
        seg = src[start:end]
        if seg.isascii():
            continue
        if tok.type == tokenize.STRING:
            i = 0
            while seg[i] not in "'\"":
                i += 1
            if "r" in seg[:i].lower():
                problems.append((tok.start, "raw string"))
                continue
        elif tok.type != tokenize.COMMENT:
            problems.append((tok.start, tokenize.tok_name[tok.type]))
            continue
        out.append(src[last:start])
        out.append("".join(escape(c) if ord(c) > 127 else c for c in seg))
        count += sum(1 for c in seg if ord(c) > 127)
        last = end
    out.append(src[last:])
    return "".join(out), count, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--check", action="store_true", help="report only; exit 1 if anything would change")
    args = ap.parse_args()
    files = []
    for p in map(pathlib.Path, args.paths):
        files += sorted(p.rglob("*.py")) if p.is_dir() else [p]
    dirty = False
    for f in files:
        src = f.read_text(encoding="utf-8")
        if src.isascii():
            continue
        new, count, problems = rewrite(src)
        for pos, what in problems:
            print(f"{f}:{pos[0]}:{pos[1]}: non-ASCII in {what}, not changed")
            dirty = True
        if count:
            dirty = True
            print(f"{f}: {count} characters {'would be ' if args.check else ''}escaped")
            if not args.check:
                compile(new, str(f), "exec")
                f.write_text(new, encoding="utf-8", newline="")
    return 1 if (dirty and args.check) else 0


if __name__ == "__main__":
    sys.exit(main())
