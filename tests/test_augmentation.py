import copy
import random
import unittest

from augmentation import AEDA_PUNCTUATIONS, augment_aeda


class AedaTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"text": "그런 차별은 하면 안 된다", "labels": 0},
            {"text": "검수된 원본 문장", "labels": 1},
        ]

    def test_preserves_originals_labels_and_word_order(self):
        before = copy.deepcopy(self.records)
        augmented = augment_aeda(self.records, seed=42)
        self.assertEqual(self.records, before)
        self.assertEqual(augmented[:2], before)
        self.assertEqual(len(augmented), 4)
        for original, variant in zip(before, augmented[2:]):
            self.assertEqual(variant["labels"], original["labels"])
            tokens = variant["text"].split()
            self.assertEqual([t for t in tokens if t not in AEDA_PUNCTUATIONS],
                             original["text"].split())
            count = sum(t in AEDA_PUNCTUATIONS for t in tokens)
            self.assertGreaterEqual(count, 1)
            self.assertLessEqual(count, int(0.3 * len(original["text"].split()) + 1))

    def test_reproducible_without_changing_global_random_state(self):
        state = random.getstate()
        first = augment_aeda(self.records, seed=7, num_aug=3)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(first, augment_aeda(self.records, seed=7, num_aug=3))
        self.assertNotEqual(first, augment_aeda(self.records, seed=8, num_aug=3))

    def test_single_word_and_empty_inputs(self):
        self.assertEqual(augment_aeda([]), [])
        records = [{"text": "한국어", "labels": 1}]
        result = augment_aeda(records, punctuation_ratio=1)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1]["text"].split()[1:], ["한국어"])
        whitespace = [{"text": " \t ", "labels": 0}]
        self.assertEqual(augment_aeda(whitespace), whitespace)

    def test_preserves_existing_whitespace_and_punctuation(self):
        text = '  "반대한다!"\t차별은  안 된다.\n'
        result = augment_aeda([{"text": text, "labels": 0}], seed=42)
        restored = result[1]["text"]
        # These input tokens are never standalone punctuation, so removing only
        # inserted punctuation tokens should recover the exact source string.
        import re
        restored = re.sub(r'(?<!\S)[.,!?;:] ', '', restored)
        self.assertEqual(restored, text)

    def test_deduplicates_candidates_and_excludes_validation_text(self):
        records = [{"text": "단어", "labels": 1}]
        held_out = {f"{punctuation} 단어" for punctuation in AEDA_PUNCTUATIONS}
        self.assertEqual(augment_aeda(records, num_aug=100, excluded_texts=held_out),
                         records)
        result = augment_aeda(records, num_aug=100)
        texts = [row["text"] for row in result]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertEqual(len(result), 7)

    def test_rejects_invalid_configuration(self):
        for num_aug in (0, -1, 1.5, True):
            with self.subTest(num_aug=num_aug), self.assertRaises(ValueError):
                augment_aeda(self.records, num_aug=num_aug)
        for ratio in (0, -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                augment_aeda(self.records, punctuation_ratio=ratio)


if __name__ == "__main__":
    unittest.main()
