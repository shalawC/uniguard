import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DOCS_PY = os.path.join(ROOT, "docs", "py")

PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
from uniguard.view import analyze_json
res = json.loads(analyze_json("a" + chr(0x200B) + "b", "v1"))
heavy = sorted(m for m in sys.modules if m.split(".")[0] in ("numpy", "torch", "transformers"))
print(json.dumps({"suspicious": res["suspicious"], "cleaned": res["policies"]["standard"]["text"],
                  "file": sys.modules["uniguard"].__file__, "heavy": heavy}))
"""


class SiteTests(unittest.TestCase):
    def test_docs_match_the_package(self):
        r = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tools", "build_site.py"), "--check"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, "docs/ is out of date; run python tools/build_site.py\n" + r.stdout)

    def test_browser_copy_runs_with_the_standard_library_only(self):
        r = subprocess.run([sys.executable, "-I", "-B", "-c", PROBE, DOCS_PY], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertTrue(out["suspicious"])
        self.assertEqual(out["cleaned"], "ab")
        self.assertTrue(os.path.abspath(out["file"]).startswith(os.path.abspath(DOCS_PY)))
        self.assertEqual(out["heavy"], [])

    def test_page_runs_in_browser_mode(self):
        with open(os.path.join(ROOT, "docs", "index.html"), encoding="ascii") as fh:
            self.assertIn('data-mode="browser"', fh.read())
        with open(os.path.join(DOCS_PY, "manifest.json"), encoding="ascii") as fh:
            manifest = json.load(fh)
        for name in manifest["files"]:
            self.assertTrue(os.path.isfile(os.path.join(DOCS_PY, "uniguard", name)), name)


if __name__ == "__main__":
    unittest.main()
