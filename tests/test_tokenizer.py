import unittest

from trainmyai.tokenizer import CharTokenizer, BPETokenizer


class TestTokenizers(unittest.TestCase):
    def test_char_roundtrip(self):
        t = CharTokenizer("hello world")
        s = "hello world"
        self.assertEqual(t.decode(t.encode(s)), s)
        self.assertEqual(t.vocab_size, len(set(s)))

    def test_bpe_roundtrip_and_compression(self):
        text = "the theater theme, the theory of the thermometer. " * 5
        bpe = BPETokenizer().train(text, vocab_size=300)
        self.assertEqual(bpe.decode(bpe.encode(text)), text)
        # merges should shrink the token count vs raw bytes
        self.assertLess(len(bpe.encode(text)), len(text.encode("utf-8")))
        self.assertGreater(len(bpe.merges), 0)

    def test_bpe_unicode(self):
        bpe = BPETokenizer().train("café résumé naïve " * 4, vocab_size=280)
        s = "café résumé"
        self.assertEqual(bpe.decode(bpe.encode(s)), s)


if __name__ == "__main__":
    unittest.main()
