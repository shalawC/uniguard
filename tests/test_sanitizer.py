import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from uniguard import custom_policy, sanitize, scan  # noqa: E402
from uniguard.sanitizer import _normalize  # noqa: E402

PERSIAN = "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"
EMOJI = "family \U0001F468\u200d\U0001F469\u200d\U0001F467 and \u2764\ufe0f"


class SanitizeTests(unittest.TestCase):
    def test_strips_zero_width_and_bidi(self):
        res = sanitize("The re\u200bsult is c\u2060lear\u202e.", "minimal")
        self.assertEqual(res.text, "The result is clear.")
        self.assertEqual(res.rule_counts()["strip:invisible"], 2)
        self.assertEqual(res.rule_counts()["strip:bidi"], 1)

    def test_folds_homoglyphs_in_standard_only(self):
        text = "The r\u0435sult is cl\u0435\u0430r."
        self.assertEqual(sanitize(text, "minimal").text, text)
        self.assertEqual(sanitize(text, "standard").text, "The result is clear.")

    def test_folds_toward_cyrillic_in_russian_word(self):
        res = sanitize("\u043c\u0438p", "standard")
        self.assertEqual(res.text, "\u043c\u0438\u0440")

    def test_zero_width_inside_homoglyph_word(self):
        res = sanitize("r\u200b\u0435sult", "standard")
        self.assertEqual(res.text, "result")

    def test_sanitized_text_scans_clean(self):
        dirty = "Th\u0435 re\u200bsult\u2003is \U000E0041\U000E0042\U000E0043clear."
        self.assertTrue(scan(dirty).suspicious)
        self.assertFalse(scan(sanitize(dirty, "standard").text).suspicious)

    def test_spaces_and_controls(self):
        res = sanitize("10\u00a0km\u2003wide\x07\x0bnext", "minimal")
        self.assertEqual(res.text, "10\u00a0km wide\nnext")
        self.assertEqual(sanitize("10\u00a0km", "aggressive").text, "10 km")

    def test_braille_blank_becomes_space(self):
        self.assertEqual(sanitize("a\u2800b", "minimal").text, "a b")

    def test_legitimate_text_survives_minimal_and_standard(self):
        for text in (PERSIAN, EMOJI, "\u0915\u094d\u200d\u0937", "\ufeffHello",
                     "\u65e5\u672c\u8a9e", "Ti\u1ebfng Vi\u1ec7t"):
            for policy in ("minimal", "standard"):
                res = sanitize(text, policy)
                self.assertEqual(res.text, text, (policy, ascii(text), res.changes))

    def test_aggressive_has_collateral(self):
        self.assertNotEqual(sanitize(PERSIAN, "aggressive").text, PERSIAN)
        self.assertNotEqual(sanitize(EMOJI, "aggressive").text, EMOJI)

    def test_nfkc_and_combining_cap_in_aggressive(self):
        self.assertEqual(sanitize("\U0001D407ello", "aggressive").text, "Hello")
        res = sanitize("a" + "\u0301" * 8, "aggressive")
        self.assertEqual(res.rule_counts()["cap:combining"], 4)

    def test_same_script_fold_only_in_aggressive(self):
        self.assertEqual(sanitize("\u0251pple", "standard").text, "\u0251pple")
        self.assertEqual(sanitize("\u0251pple", "aggressive").text, "apple")

    def test_custom_policy(self):
        p = custom_policy("minimal", normalization="NFKC", name="minimal+nfkc")
        res = sanitize("\uff21BC", p)
        self.assertEqual(res.text, "ABC")
        self.assertEqual(res.policy, "minimal+nfkc")


ATTACKED = ("Th\u0435 \u0441\u0430t s\u0430t \u043en \u0430 m\u0430t \u0430nd "
            "\u0441\u043e\u0440i\u0435d \u0430 n\u043et\u0435.")  # whole and mostly-Cyrillic words


class DocumentLevelHomoglyphTests(unittest.TestCase):
    def test_whole_and_mostly_replaced_words_are_restored(self):
        res = sanitize(ATTACKED, "standard")
        self.assertEqual(res.text, "The cat sat on a mat and copied a note.")
        self.assertIn("fold:homoglyph", res.rule_counts())

    def test_whole_lookalike_word_in_another_script_is_folded_when_attacked(self):
        res = sanitize(ATTACKED + " The (\u03a4\u0395) value.", "standard")
        self.assertTrue(res.text.endswith("The (TE) value."), ascii(res.text))

    def test_genuine_russian_word_survives_inside_attacked_text(self):
        text = ("Th\u0435 Russi\u0430n w\u043erd \u043f\u0440\u0438\u0432\u0435\u0442 is \u0430 "
                "friendly gr\u0435\u0435ting th\u0430t m\u0435\u0430ns h\u0435ll\u043e.")
        self.assertEqual(sanitize(text, "standard").text,
                         "The Russian word \u043f\u0440\u0438\u0432\u0435\u0442 is a friendly greeting "
                         "that means hello.")

    def test_minimal_does_not_fold(self):
        self.assertEqual(sanitize(ATTACKED, "minimal").text, ATTACKED)

    def test_genuine_foreign_words_and_math_are_untouched(self):
        for text in ("The Russian word \u0443\u0445\u043e means ear.",
                     "Let \u03b1 and \u03c1 denote rates, with \u03b1 < \u03c1 and \u03bd fixed.",
                     "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! Hello, world."):
            for policy in ("standard", "aggressive"):
                self.assertEqual(sanitize(text, policy).text, text, (policy, ascii(text)))


class PaddingTests(unittest.TestCase):
    """Padding inserted around legitimate characters must not strip their protection."""

    def test_emoji_variation_selector_survives_padding(self):
        padded = "peace \u262e\u200b\ufe0f\u200b"
        self.assertEqual(sanitize(padded, "minimal").text, "peace \u262e\ufe0f")

    def test_persian_zwnj_survives_padding(self):
        padded = "\u0645\u06cc\u200b\u200c\u200b\u062e\u0648\u0627\u0647\u0645"
        self.assertEqual(sanitize(padded, "minimal").text, PERSIAN)

    def test_emoji_zwj_and_keycap_survive_padding(self):
        padded = "\U0001F468\u200b\u200d\u200b\U0001F469 1\u200b\ufe0f\u200b\u20e3"
        self.assertEqual(sanitize(padded, "minimal").text, "\U0001F468\u200d\U0001F469 1\ufe0f\u20e3")


class NormalizeTests(unittest.TestCase):
    def test_matches_whole_string_normalization(self):
        import unicodedata
        samples = [
            "e\u0301 cafe\u0301 \u1100\u1161 a\u0323\u0302 \uff21\u2460 \ufb01ne",
            "\u0915\u093c x \u0b47\u0b3e y \u30ab\uff9e",
            "plain ascii only",
        ]
        for s in samples:
            for form in ("NFC", "NFKC"):
                out, changes = _normalize(s, form)
                self.assertEqual(out, unicodedata.normalize(form, s), (form, ascii(s)))
                self.assertEqual(bool(changes), out != s)


if __name__ == "__main__":
    unittest.main()
