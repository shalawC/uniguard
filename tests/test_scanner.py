import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from uniguard import scan  # noqa: E402
from uniguard.scripts import is_suspicious_mix, script_of  # noqa: E402


class ScriptTests(unittest.TestCase):
    def test_script_lookup(self):
        self.assertEqual(script_of("a"), "Latin")
        self.assertEqual(script_of("\u0430"), "Cyrillic")
        self.assertEqual(script_of("\u03bf"), "Greek")
        self.assertEqual(script_of("\u0645"), "Arabic")
        self.assertEqual(script_of("\u65e5"), "Han")
        self.assertEqual(script_of("1"), "Common")
        self.assertEqual(script_of("\u0301"), "Inherited")

    def test_allowed_mixes(self):
        self.assertTrue(is_suspicious_mix({"Latin", "Cyrillic"}))
        self.assertFalse(is_suspicious_mix({"Han", "Hiragana", "Katakana"}))
        self.assertFalse(is_suspicious_mix({"Latin"}))


class ScannerTests(unittest.TestCase):
    def test_clean_text_has_no_findings(self):
        rep = scan("Plain English text, nothing odd. 42 apples.")
        self.assertEqual(rep.findings, [])
        self.assertEqual(rep.risk, 0.0)
        self.assertFalse(rep.suspicious)

    def test_zero_width_characters_flagged(self):
        rep = scan("The re\u200bsult is c\u200dlear\u2060.")
        self.assertEqual(rep.counts.get("invisible"), 3)
        self.assertEqual(rep.max_severity, "high")

    def test_hidden_run_detected(self):
        rep = scan("hi" + "\U000E0041" * 5 + " there")
        self.assertIn("hidden_run", rep.counts)
        self.assertEqual(rep.counts["tag"], 5)

    def test_homoglyph_in_latin_word(self):
        rep = scan("The r\u0435sult")
        kinds = [(f.kind, f.severity, f.index) for f in rep.findings]
        self.assertIn(("mixed_script", "high", 5), kinds)

    def test_latin_intruder_in_cyrillic_word(self):
        rep = scan("\u043f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438p")  # Latin p in a Russian word
        self.assertEqual(rep.counts.get("mixed_script"), 1)
        self.assertEqual(rep.findings[0].index, 9)

    def test_bidi_override_flagged(self):
        rep = scan("abc\u202edef")
        self.assertEqual(rep.counts.get("bidi"), 1)

    def test_styled_and_space_findings(self):
        rep = scan("\U0001D407ello\u2003world")
        self.assertEqual(rep.counts.get("styled_letter"), 1)
        self.assertEqual(rep.counts.get("space"), 1)

    def test_combining_stack(self):
        rep = scan("a" + "\u0301" * 8 + "b")
        self.assertEqual(rep.counts.get("combining_stack"), 8)


class DocumentLevelHomoglyphTests(unittest.TestCase):
    ATTACKED = ("Th\u0435 \u0441\u0430t s\u0430t \u043en \u0430 m\u0430t \u0430nd "
                "\u0441\u043e\u0440i\u0435d \u0430 n\u043et\u0435.")

    def test_every_imitating_letter_is_flagged(self):
        rep = scan(self.ATTACKED)
        n_cyrillic = sum(1 for c in self.ATTACKED if not c.isascii())
        self.assertEqual(rep.counts.get("homoglyph"), n_cyrillic)
        self.assertNotIn("mixed_script", rep.counts)

    def test_genuine_foreign_words_and_math_not_flagged(self):
        self.assertFalse(scan("The Russian word \u0443\u0445\u043e means ear.").findings)
        self.assertFalse(scan("Let \u03b1 and \u03c1 denote rates, with \u03b1 < \u03c1.").findings)


class LegitimateContextTests(unittest.TestCase):
    """Normal writing must not be reported."""

    def test_persian_zwnj(self):
        rep = scan("\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645")
        self.assertFalse(rep.findings)
        self.assertEqual(rep.legit_counts.get("invisible"), 1)

    def test_kurdish_sorani_zwnj(self):
        rep = scan("\u06a9\u0648\u0631\u062f\u06cc\u200c\u06cc\u06d5")
        self.assertFalse(rep.findings)

    def test_hindi_zwj_after_virama(self):
        rep = scan("\u0915\u094d\u200d\u0937")
        self.assertFalse(rep.findings)

    def test_emoji_sequences(self):
        text = ("family \U0001F468\u200d\U0001F469\u200d\U0001F467, heart \u2764\ufe0f, "
                "keycap 1\ufe0f\u20e3, flag \U0001F3F4\U000E0067\U000E0062\U000E0073"
                "\U000E0063\U000E0074\U000E007F")
        rep = scan(text)
        self.assertFalse(rep.findings, rep.findings)

    def test_rtl_marks_in_hebrew_text(self):
        rep = scan("\u05e9\u05dc\u05d5\u05dd\u200f 123")
        self.assertFalse(rep.findings)

    def test_bom_at_start_only(self):
        self.assertFalse(scan("\ufeffHello").findings)
        self.assertEqual(scan("Hel\ufefflo").counts.get("invisible"), 1)

    def test_japanese_and_vietnamese(self):
        self.assertFalse(scan("\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8").findings)
        self.assertFalse(scan("Ti\u1ebfng Vi\u1ec7t").findings)

    def test_greek_and_russian_text(self):
        self.assertFalse(scan("\u039a\u03b1\u03bb\u03b7\u03bc\u03ad\u03c1\u03b1").findings)
        self.assertFalse(scan("\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440").findings)


if __name__ == "__main__":
    unittest.main()


class ScannerV2RuleTests(unittest.TestCase):
    """The v2 rule set lowers two visible-only Arabic-script cases; everything else is unchanged."""

    KURDISH = "\u06a9\u0648\u0631\u062f"  # a Kurdish word in Arabic script

    def test_boundary_zwnj_low_in_v2_only(self):
        text = f"{self.KURDISH}\u200c {self.KURDISH}"  # ZWNJ before a space
        self.assertTrue(scan(text).suspicious)
        rep = scan(text, rules="v2")
        self.assertFalse(rep.suspicious)
        self.assertEqual(rep.max_severity, "low")

    def test_zwnj_after_digit_low_in_v2(self):
        self.assertFalse(scan(f"1990\u200c{self.KURDISH}", rules="v2").suspicious)

    def test_zwnj_between_letters_stays_legitimate(self):
        text = f"{self.KURDISH}\u200c{self.KURDISH}"
        for rules in ("v1", "v2"):
            self.assertEqual(scan(text, rules=rules).findings, [])

    def test_doubled_or_latin_boundary_zwnj_still_flagged(self):
        self.assertTrue(scan(f"{self.KURDISH}\u200c\u200c {self.KURDISH}", rules="v2").suspicious)
        self.assertTrue(scan("word\u200c next", rules="v2").suspicious)

    def test_non_lookalike_latin_letter_in_arabic_word(self):
        text = f"{self.KURDISH}T{self.KURDISH}"
        self.assertTrue(scan(text).suspicious)
        self.assertFalse(scan(text, rules="v2").suspicious)

    def test_latin_attacks_unchanged(self):
        for text in ("p\u0430yp\u0430l \u0430nd \u0430ppl\u0435 \u0430r\u0435 h\u0435r\u0435",
                     "z\u200be\u200br\u200bo\u200b w\u200bi\u200bd\u200bt\u200bh"):
            self.assertEqual(scan(text, rules="v2").max_severity, scan(text).max_severity)
            self.assertTrue(scan(text, rules="v2").suspicious)

    def test_unknown_rule_set_rejected(self):
        with self.assertRaises(ValueError):
            scan("text", rules="v3")
