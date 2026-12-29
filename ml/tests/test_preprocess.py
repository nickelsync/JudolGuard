import unittest
from ml.pipeline.preprocess import preprocess, tokenize

class TestPreprocess(unittest.TestCase):
    def test_pmin_casefold_url_mention(self):
        self.assertEqual(preprocess("Cek HTTPS://x.co/a @Budi SEKARANG", "P-min"),
                         "cek url user sekarang")
    def test_pmin_does_not_fix_obfuscation(self):
        self.assertIn("m0d4l", preprocess("m0d4l kecil", "P-min"))
    def test_pfull_leet(self):
        self.assertEqual(preprocess("m0d4l 53r1u5", "P-full"), "modal serius")
    def test_pfull_amount_kept(self):
        self.assertIn("100rb", preprocess("modal 100rb saja", "P-full"))
    def test_pfull_separator_join(self):
        self.assertEqual(preprocess("m.o.d.a.l b_e_a_s_i_s_w_a", "P-full"),
                         "modal beasiswa")
        self.assertEqual(preprocess("s t r i k e r tim", "P-full"), "striker tim")
    def test_pfull_homoglyph_and_font(self):
        self.assertEqual(preprocess("dеро", "P-full"), "depo")  # Cyrillic e,p,o
        self.assertEqual(preprocess("𝗺𝗼𝗱𝗮𝗹", "P-full"), "modal")
    def test_pfull_negation_kept_stopword_removed(self):
        out = preprocess("ini tidak untuk kamu", "P-full")
        self.assertIn("tidak", out); self.assertNotIn("untuk", out.split())
    def test_empty_and_emoji_only(self):
        self.assertEqual(preprocess("", "P-full"), "")
        self.assertEqual(tokenize(preprocess("🎰🎰", "P-full")), [])
    def test_tokenize_min_two_chars(self):
        self.assertEqual(tokenize("a bb ccc"), ["bb", "ccc"])

if __name__ == "__main__":
    unittest.main()
