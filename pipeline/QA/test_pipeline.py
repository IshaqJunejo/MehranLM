import os
import sys
import tempfile
import unittest
from pathlib import Path

from transformers import AutoTokenizer

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from cleaning.corpus_cleaning import (
    clean_text,
    is_punctuation,
    is_sindhi_text,
    sindhi_safe_normalize,
)
from QA.audit_corpus import analyze_lines, load_directory_stats
from tokenization.tokenizer import train_bpe
from model.transformer.train_transformer import tokenize_and_pack


class TestCorpusCleaning(unittest.TestCase):
    def test_is_punctuation_accepts_int_codepoints(self):
        self.assertTrue(is_punctuation(ord(".")))
        self.assertTrue(is_punctuation(ord("،")))
        self.assertTrue(is_punctuation(ord("؟")))
        self.assertFalse(is_punctuation(ord("a")))
        self.assertFalse(is_punctuation(ord("1")))

    def test_is_sindhi_text_counts_punctuation_and_rejects_latin(self):
        self.assertTrue(is_sindhi_text("سنڌي..."))
        self.assertFalse(is_sindhi_text("Hello world..."))
        self.assertFalse(is_sindhi_text("   "))

    def test_sindhi_safe_normalize_preserves_aspiration_and_fixes_variants(self):
        aspirated = "گھر جھاز پڙھڻ ڳالھ سامھون جنھن"
        self.assertEqual(sindhi_safe_normalize(aspirated), aspirated)

        non_aspirated = "ھڪ آھي اھو شھر پھرين جڏھن توھان رھيو تہ بہ نہ"
        expected = "هڪ آهي اهو شهر پهرين جڏهن توهان رهيو ته به نه"
        self.assertEqual(sindhi_safe_normalize(non_aspirated), expected)

    def test_sindhi_safe_normalize_preserves_distinct_kafs(self):
        text = "ڪتاب کٽ أكبر"
        self.assertEqual(sindhi_safe_normalize(text), text)

    def test_clean_text_applies_normalization(self):
        raw = "<b>ھڪ آھي تہ گھر</b>"
        cleaned = clean_text(raw)
        self.assertEqual(cleaned, "هڪ آهي ته گھر")

    def test_clean_text_removes_markup_punctuation_artifacts(self):
        raw = "جن ۾ (شير)، [[ٻلي]]، وغيره شامل آهن. . ۽ ( ) سال (1976) ۾ سنڌي..."
        cleaned = clean_text(raw)
        self.assertEqual(cleaned, "جن ۾ (شير)، وغيره شامل آهن. ۽ سال (1976) ۾ سنڌي...")


class TestTokenizerNormalizer(unittest.TestCase):
    def test_train_bpe_normalizer_route_matches_context_safe_rule(self):
        sample_corpus = (
            "گھر جھاز پڙھڻ ڳالھ سامھون جنھن\n"
            "ھڪ آھي اھو شھر پھرين جڏھن توھان رھيو تہ بہ نہ\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tok = train_bpe(sample_corpus, num_merges=50, save_dir=tmpdir)
            normalized = tok.normalizer.normalize_str("ھڪ آھي تہ گھر")
            self.assertIn("هڪ", normalized)
            self.assertIn("آهي", normalized)
            self.assertIn("ته", normalized)
            self.assertIn("گھر", normalized)

            hf_tok = AutoTokenizer.from_pretrained(tmpdir)
            ids = hf_tok.encode("سنڌي ٻولي آهي", add_special_tokens=False)
            self.assertGreater(len(ids), 0)


class TestAuditCorpus(unittest.TestCase):
    def test_load_and_analyze_lines(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "a.txt"
            p2 = Path(tmpdir) / "b.txt"
            p1.write_text("سنڌي هڪ قديم ٻولي آهي.\nگھر\n", encoding="utf-8")
            p2.write_text("سنڌي هڪ قديم ٻولي آهي.\nاگر یک لبه\n", encoding="utf-8")

            chars, words, file_lines = load_directory_stats(tmpdir)
            stats = analyze_lines(file_lines)

            self.assertEqual(stats["total_non_empty_lines"], 4)
            self.assertEqual(stats["unique_lines"], 3)
            self.assertEqual(stats["exact_duplicate_lines"], 1)
            self.assertEqual(stats["per_file"]["a.txt"]["le_3_words"], 1)
            self.assertEqual(stats["per_file"]["b.txt"]["lines_with_markers_no_sindhi_unique"], 1)
            self.assertGreater(chars["ه"], 0)
            self.assertGreater(words["سنڌي"], 0)


class TestTransformerPacking(unittest.TestCase):
    def test_tokenize_and_pack_wraps_bos_eos_and_shapes_blocks(self):
        tok_dir = PIPELINE_DIR / "tokenization" / "files"
        tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
        lines = [
            "سنڌو درياهه پاڪستان جو سڀ کان وڏو درياهه آهي."
        ] * 20

        blocks, total_chars = tokenize_and_pack(lines, tokenizer, block_size=32)
        self.assertEqual(blocks.ndim, 2)
        self.assertEqual(blocks.size(1), 32)
        self.assertGreater(blocks.size(0), 0)
        self.assertEqual(blocks[0, 0].item(), tokenizer.bos_token_id)
        self.assertGreater(total_chars, 0)


if __name__ == "__main__":
    unittest.main()
