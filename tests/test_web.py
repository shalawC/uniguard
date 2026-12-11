import http.client
import json
import math
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from uniguard import view, web  # noqa: E402

UI = os.path.join(os.path.dirname(__file__), "..", "src", "uniguard", "ui")
ZWSP, ZWNJ, ZWJ = chr(0x200B), chr(0x200C), chr(0x200D)


def rebuild(pieces):
    return "".join(p["t"] if "t" in p else p["c"] for p in pieces)


class AnalyzeTests(unittest.TestCase):
    def test_zero_width_spaces_become_badges(self):
        text = "hid" + ZWSP + "den" + ZWSP
        res = web.analyze(text)
        self.assertTrue(res["suspicious"])
        badges = [p for p in res["pieces"] if p.get("f")]
        self.assertEqual(len(badges), 2)
        self.assertTrue(all(p["badge"] and p["label"] == "ZWSP" for p in badges))
        self.assertEqual(res["policies"]["standard"]["text"], "hidden")
        self.assertEqual(rebuild(res["pieces"]), text)

    def test_legitimate_joiners_are_kept_not_flagged(self):
        persian = chr(0x0645) + chr(0x06CC) + ZWNJ + chr(0x062E) + chr(0x0648) + chr(0x0627) + chr(0x0647) + chr(0x0645)
        emoji = chr(0x1F468) + ZWJ + chr(0x1F469)
        for text in (persian, emoji):
            res = web.analyze(text)
            self.assertFalse(res["suspicious"])
            self.assertEqual(res["findings"], [])
            kept = [p for p in res["pieces"] if "kept" in p]
            self.assertEqual([p["kept"] for p in kept], ["invisible"])
            self.assertEqual(res["policies"]["standard"]["text"], text)

    def test_homoglyphs_are_highlighted_and_folded(self):
        text = "Th" + chr(0x0435) + " r" + chr(0x0435) + "sults w" + chr(0x0435) + "r" + chr(0x0435) + " fine"
        res = web.analyze(text)
        flagged = [p for p in res["pieces"] if p.get("f")]
        self.assertTrue(flagged)
        self.assertFalse(any(p["badge"] for p in flagged))  # visible letters, shown as themselves
        self.assertEqual(res["policies"]["standard"]["text"], "The results were fine")
        edit = res["policies"]["standard"]["edits"][0]
        self.assertEqual((edit["from"], edit["to"], edit["count"]), (chr(0x0435), "e", 4))

    def test_pieces_rebuild_every_sample(self):
        with open(os.path.join(UI, "samples.json"), encoding="ascii") as fh:
            samples = json.load(fh)
        self.assertGreaterEqual(len(samples), 6)
        for s in samples:
            self.assertEqual(rebuild(web.analyze(s["text"])["pieces"]), s["text"], s["name"])

    def test_bad_rules_rejected(self):
        with self.assertRaises(ValueError):
            web.analyze("x", rules="v9")

    def test_labels(self):
        self.assertEqual(view._label(ZWSP), "ZWSP")
        self.assertEqual(view._label(chr(0xFE0F)), "VS16")
        self.assertEqual(view._label(chr(0xE0041)), "TAG A")
        self.assertEqual(view._label(chr(0x07)), "^G")
        self.assertEqual(view._label(chr(0x2009)), "SP")


class FakePool:
    def score(self, texts):
        return [("loglik", "Log-likelihood (GPT-2)", -2.68, [-1.5, -3.0]),
                ("classifier", "RoBERTa-base classifier", 0.98, [float("nan"), 0.1])]


class DetectTests(unittest.TestCase):
    def test_verdicts_against_thresholds(self):
        res = web.detect("a" + ZWSP + "b", "standard", pool=FakePool())
        self.assertTrue(res["cleaned_differs"])
        loglik, clf = res["rows"]
        self.assertEqual(loglik["original"], {"score": -1.5, "machine": True})
        self.assertEqual(loglik["cleaned"], {"score": -3.0, "machine": False})
        self.assertEqual(clf["original"], {"score": None, "machine": None})  # too short to score

    def test_thresholds_are_the_papers(self):
        self.assertEqual([d[0] for d in web.DETECTORS], ["loglik", "fast-detectgpt", "classifier"])
        self.assertTrue(all(math.isfinite(d[2]) for d in web.DETECTORS))


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = web.make_server("127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(method, path, body=body, headers=headers or {})
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, r.getheader("Content-Type"), data

    def post(self, path, obj, **headers):
        h = {"Content-Type": "application/json"}
        h.update(headers)
        return self.request("POST", path, json.dumps(obj).encode("utf-8"), h)

    def test_static_files(self):
        for path, kind in (("/", "text/html"), ("/app.js", "javascript"), ("/theme.js", "javascript"),
                           ("/style.css", "text/css"), ("/samples.json", "application/json")):
            status, ctype, data = self.request("GET", path)
            self.assertEqual(status, 200, path)
            self.assertIn(kind, ctype)
            self.assertTrue(data)

    def test_status(self):
        status, _, data = self.request("GET", "/api/status")
        self.assertEqual(status, 200)
        info = json.loads(data)
        self.assertEqual(info["policies"], ["minimal", "standard", "aggressive"])
        self.assertIsInstance(info["detectors_available"], bool)

    def test_analyze_endpoint(self):
        status, _, data = self.post("/api/analyze", {"text": "a" + ZWSP + "b", "rules": "v2"})
        self.assertEqual(status, 200)
        res = json.loads(data)
        self.assertTrue(res["suspicious"])
        self.assertEqual(res["rules"], "v2")

    def test_rejects_other_sites(self):
        status, _, _ = self.post("/api/analyze", {"text": "x"}, Host="evil.example")
        self.assertEqual(status, 403)
        status, _, _ = self.post("/api/analyze", {"text": "x"}, Origin="http://evil.example")
        self.assertEqual(status, 403)
        status, _, _ = self.request("GET", "/", headers={"Host": "attacker.test:8765"})
        self.assertEqual(status, 403)

    def test_rejects_bad_requests(self):
        status, _, _ = self.request("POST", "/api/analyze", b"text=x", {"Content-Type": "application/x-www-form-urlencoded"})
        self.assertEqual(status, 415)
        status, _, _ = self.request("POST", "/api/analyze", b"{not json", {"Content-Type": "application/json"})
        self.assertEqual(status, 400)
        status, _, _ = self.post("/api/analyze", {"text": "x" * (web.MAX_CHARS + 1)})
        self.assertEqual(status, 413)
        status, _, _ = self.post("/api/analyze", {"text": "x", "rules": "v9"})
        self.assertEqual(status, 400)
        status, _, _ = self.request("GET", "/../pyproject.toml")
        self.assertEqual(status, 404)


class AsciiSourceTests(unittest.TestCase):
    def test_interface_files_are_ascii(self):
        for name in os.listdir(UI):
            with open(os.path.join(UI, name), "rb") as fh:
                data = fh.read()
            self.assertTrue(all(b < 128 for b in data), name)


if __name__ == "__main__":
    unittest.main()
