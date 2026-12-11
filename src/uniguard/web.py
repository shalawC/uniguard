"""Local web interface: ``python -m uniguard ui``.

A single page (``uniguard/ui/``) and a small JSON API, served on this computer with the
standard library only. The page shows :func:`uniguard.view.analyze`, which calls the same
:func:`~uniguard.scan` and :func:`~uniguard.sanitize` as the command line. AI-text detector
scores are optional: the models load on first use and need the ``detectors`` extra (numpy,
torch, transformers). The interface inspects and cleans text; it has no way to add hidden
characters.
"""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import math
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Optional, Sequence
from urllib.parse import urlsplit

from . import __version__
from .confusables import DEFAULT, Confusables
from .sanitizer import POLICIES, sanitize
from .scanner import RULE_SETS
from .view import analyze

__all__ = ["analyze", "detect", "make_server", "serve", "status"]

MAX_CHARS = 100_000      # longest text the API accepts
MAX_BODY = 8 * MAX_CHARS  # bytes: room for UTF-8 and JSON escapes

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/theme.js": ("theme.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/samples.json": ("samples.json", "application/json"),
}
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")

# The paper's deployed thresholds: each flags 1% of 1,002 human RAID calibration texts as machine-generated.
DETECTORS = (
    ("loglik", "Log-likelihood (GPT-2)", -2.679892675289439),
    ("fast-detectgpt", "Fast-DetectGPT (GPT-2)", 3.525021590353336),
    ("classifier", "RoBERTa-base classifier", 0.9839791059494019),
)
THRESHOLD_NOTE = ("Thresholds from the paper: each one flags 1% of 1,002 human-written RAID texts "
                  "(abstracts, books, news) as machine-generated.")


# ---------------------------------------------------------------- AI-text detectors (optional)

def detectors_available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("numpy", "torch", "transformers"))


class _DetectorPool:
    """The three detectors, loaded once on first use; one request scores at a time."""

    def __init__(self):
        self._lock = threading.Lock()
        self._loaded: Optional[list] = None

    @property
    def loaded(self) -> bool:
        return self._loaded is not None

    def score(self, texts: Sequence[str]) -> list:
        with self._lock:
            if self._loaded is None:
                from .detectors import build

                self._loaded = [(name, label, thr, build(name)) for name, label, thr in DETECTORS]
            return [(name, label, thr, list(det(list(texts)))) for name, label, thr, det in self._loaded]


POOL = _DetectorPool()


def _verdict(score: float, threshold: float) -> dict:
    if score is None or math.isnan(score):
        return {"score": None, "machine": None}
    return {"score": round(float(score), 4), "machine": bool(score > threshold)}


def detect(text: str, policy: str = "standard", confusables: Confusables = DEFAULT, pool=None) -> dict:
    """Detector scores for the text as given and after sanitizing it with ``policy``."""
    pool = pool or POOL
    cleaned = sanitize(text, policy, confusables).text
    t0 = time.perf_counter()
    rows = [{"name": name, "label": label, "threshold": thr,
             "original": _verdict(scores[0], thr), "cleaned": _verdict(scores[1], thr)}
            for name, label, thr, scores in pool.score([text, cleaned])]
    return {"policy": policy, "cleaned_differs": cleaned != text, "rows": rows,
            "seconds": round(time.perf_counter() - t0, 2), "note": THRESHOLD_NOTE}


def status() -> dict:
    return {"version": __version__, "policies": list(POLICIES), "rules": list(RULE_SETS), "max_chars": MAX_CHARS,
            "detectors_available": detectors_available(), "detectors_loaded": POOL.loaded,
            "detectors": [{"name": n, "label": label, "threshold": t} for n, label, t in DETECTORS],
            "threshold_note": THRESHOLD_NOTE}


# ---------------------------------------------------------------- HTTP

def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _Handler(BaseHTTPRequestHandler):
    server_version = f"uniguard/{__version__}"

    def log_message(self, fmt, *args):  # keep the console quiet; errors still reach the page
        pass

    # -- helpers
    def _host_ok(self) -> bool:
        if not self.server.local_only:
            return True
        host = urlsplit("//" + (self.headers.get("Host") or "")).hostname or ""
        if not _is_loopback(host):  # blocks DNS-rebinding pages from reaching this server
            return False
        origin = self.headers.get("Origin")
        return origin is None or _is_loopback(urlsplit(origin).hostname or "")

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=True).encode("ascii"), "application/json")

    def _refuse(self, code: int, message: str) -> None:
        """Answer an error before reading the body: read and drop it first, or the client sees a reset."""
        try:
            left = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            left = 0
        if left > 16 * MAX_BODY:
            self.close_connection = True
        else:
            while left > 0:
                chunk = self.rfile.read(min(left, 65536))
                if not chunk:
                    break
                left -= len(chunk)
        self._json(code, {"error": message})

    # -- routes
    def do_GET(self):  # noqa: N802 - http.server naming
        if not self._host_ok():
            return self._json(403, {"error": "This server only answers pages served from this computer."})
        path = urlsplit(self.path).path
        if path == "/api/status":
            return self._json(200, status())
        if path in STATIC:
            name, ctype = STATIC[path]
            return self._send(200, (resources.files("uniguard") / "ui" / name).read_bytes(), ctype)
        return self._json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if not self._host_ok():
            return self._refuse(403, "This server only answers pages served from this computer.")
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            return self._refuse(415, "send JSON")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            return self._refuse(413, f"send at most {MAX_CHARS:,} characters")
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return self._json(400, {"error": "the request is not valid JSON"})
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str):
            return self._json(400, {"error": "missing text"})
        if len(text) > MAX_CHARS:
            return self._json(413, {"error": f"the text has {len(text):,} characters; the limit is {MAX_CHARS:,}"})

        path = urlsplit(self.path).path
        if path == "/api/analyze":
            rules = body.get("rules", "v1")
            if rules not in RULE_SETS:
                return self._json(400, {"error": f"rules must be one of {list(RULE_SETS)}"})
            return self._json(200, analyze(text, rules, self.server.confusables))
        if path == "/api/detect":
            policy = body.get("policy", "standard")
            if policy not in POLICIES:
                return self._json(400, {"error": f"policy must be one of {list(POLICIES)}"})
            if not detectors_available():
                return self._json(503, {"error": "AI-text detectors need numpy, torch and transformers: "
                                                 "pip install -e \".[detectors]\""})
            try:
                return self._json(200, detect(text, policy, self.server.confusables))
            except (RuntimeError, OSError, ValueError) as exc:
                return self._json(503, {"error": f"the detectors could not run: {exc}"})
        return self._json(404, {"error": "not found"})


def make_server(host: str = "127.0.0.1", port: int = 8765, confusables: Confusables = DEFAULT) -> ThreadingHTTPServer:
    """The HTTP server, not yet serving (``port=0`` picks a free port)."""
    srv = ThreadingHTTPServer((host, port), _Handler)
    srv.daemon_threads = True
    srv.confusables = confusables
    srv.local_only = _is_loopback(host)
    return srv


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True,
          confusables: Confusables = DEFAULT) -> None:
    """Serve the interface until Ctrl+C; if ``port`` is taken, use a free one."""
    try:
        srv = make_server(host, port, confusables)
    except OSError:
        srv = make_server(host, 0, confusables)
    shown = "localhost" if srv.local_only else host
    url = f"http://{shown}:{srv.server_address[1]}/"
    print(f"uniguard {__version__} interface: {url}  (Ctrl+C to stop)", flush=True)
    if not srv.local_only:
        print("warning: listening beyond this computer; anyone who can reach it can use the interface", flush=True)
    if open_browser:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
