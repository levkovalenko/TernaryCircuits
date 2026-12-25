from unittest import TestCase
from analyze import cut, divergence, EOS

class PrefixTest(TestCase):
    def test_stop(self):
        self.assertEqual(cut([1,EOS,EOS,2]),[1,EOS])
        self.assertEqual(cut([EOS,1]),[EOS])
        self.assertEqual(cut([1,2]),[1,2])

    def test_first_mismatch(self):
        self.assertEqual(divergence([1,2],[1,2]),'')
        self.assertEqual(divergence([1,2],[1,EOS]),2)
        self.assertEqual(divergence([2,3],[1,3]),1)
        self.assertEqual(divergence([1],[1,2]),2)
