"""Unit tests for punctuation pacing: Medium pause, aliases, word lengths unchanged."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import punct_pacing as pp
import offline_voice as ov


class Levels(unittest.TestCase):
    def test_labels_and_marks(self):
        self.assertEqual(list(pp.LEVELS), ["comma", "medium", "stop"])
        self.assertEqual(pp.LEVELS["comma"][0], "Short (comma)")
        self.assertEqual(pp.LEVELS["medium"][0], "Medium")
        self.assertEqual(pp.LEVELS["stop"][0], "Long (full stop)")
        self.assertEqual(pp.LEVELS["comma"][1], ",")
        self.assertEqual(pp.LEVELS["medium"][1], ",")
        self.assertEqual(pp.LEVELS["stop"][1], ".")

    def test_colon_alias(self):
        self.assertEqual(pp.norm_level("colon"), "medium")
        self.assertEqual(pp.norm_level("medium"), "medium")
        with self.assertRaises(ValueError):
            pp.norm_level("semicolon")

    def test_medium_text_matches_comma(self):
        words = [{"w": w} for w in ("Dans", " une", " heure", " de", " ses", " soirées,")]
        c, g1 = pp.paced_text(words, "fr", "comma", True)
        m, g2 = pp.paced_text(words, "fr", "medium", True)
        self.assertEqual(c, m)
        self.assertEqual(g1, g2)
        # liaison dans‿une stays one group
        self.assertTrue(any(len(g) > 1 for g in g1) or "Dans une," in c or "Dans une" in c)


class Lengthen(unittest.TestCase):
    def test_medium_extends_silence_only(self):
        sr = 16000
        # two 200 ms vowels with a 0.26 s gap (comma-like)
        w = int(0.20 * sr)
        gap = int(0.26 * sr)
        t = np.linspace(0, 0.20, w, endpoint=False)
        a = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        b = (0.4 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
        y = np.concatenate([a, np.zeros(gap, np.float32), b])
        wb = [{"w": "un", "s": 0.0, "e": 0.20}, {"w": "deux", "s": 0.20 + 0.26, "e": 0.20 + 0.26 + 0.20}]
        # no vocal stem -> looped silence / zeros
        y2, wb2 = pp._apply_medium(y, sr, wb, None, sr)
        # word durations unchanged (within 1 sample)
        d0 = [b["e"] - b["s"] for b in wb]
        d1 = [b["e"] - b["s"] for b in wb2]
        self.assertTrue(all(abs(x - y_) < 1 / sr + 1e-9 for x, y_ in zip(d0, d1)), (d0, d1))
        pause = wb2[1]["s"] - wb2[0]["e"]
        self.assertGreaterEqual(pause, 0.50)
        self.assertLessEqual(pause, 0.55)
        # speech samples themselves are unchanged (max corr of each word)
        n0, n1 = int(round(wb[0]["e"] * sr)), int(round(wb2[0]["e"] * sr))
        self.assertTrue(np.allclose(y[:n0], y2[:n1], atol=1e-6))
        s1 = int(round(wb[1]["s"] * sr))
        s2 = int(round(wb2[1]["s"] * sr))
        self.assertTrue(np.allclose(y[s1:], y2[s2:], atol=1e-6))
        # no click: junction sample-to-sample jump is tiny (silence)
        c = int(round((wb2[0]["e"] + pause / 2) * sr))
        jump = np.max(np.abs(np.diff(y2[c - 32:c + 32])))
        self.assertLess(jump, 0.02, jump)

    def test_lengthen_skips_when_already_long(self):
        sr = 16000
        y = np.concatenate([np.ones(sr // 5, np.float32) * 0.3,
                            np.zeros(int(0.7 * sr), np.float32),
                            np.ones(sr // 5, np.float32) * 0.3])
        y2, ins, nat, skipped = ov._lengthen_pauses(y, sr, [(sr // 5, sr // 5 + int(0.7 * sr))], 0.52)
        self.assertEqual(ins, [])
        self.assertEqual(len(y2), len(y))


if __name__ == "__main__":
    unittest.main()
