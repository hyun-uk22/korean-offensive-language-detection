import copy
import random
import unittest

from augmentation import AEDA_PUNCTUATIONS
from training_data import AedaEpochDataset


class CharacterTokenizer:
    def __call__(self, text, *, truncation, max_length):
        ids = [ord(character) for character in text][:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class EpochAugmentationTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"text": "차별은 하면 안 된다", "labels": 0},
            {"text": "원본의 공격 대상 유지", "labels": 1},
        ]
        tokenizer = CharacterTokenizer()
        self.tokens = [{**tokenizer(r["text"], truncation=True, max_length=128),
                        "labels": r["labels"]} for r in self.records]
        self.dataset = AedaEpochDataset(self.records, self.tokens, tokenizer, 128,
                                        num_aug=3)

    def test_variants_refresh_each_epoch_and_reproduce_on_revisit(self):
        epoch_zero = [self.dataset.get_record(i) for i in range(2, len(self.dataset))]
        self.dataset.set_epoch(1)
        epoch_one = [self.dataset.get_record(i) for i in range(2, len(self.dataset))]
        self.assertNotEqual(epoch_zero, epoch_one)
        self.dataset.set_epoch(0)
        self.assertEqual(epoch_zero,
                         [self.dataset.get_record(i) for i in range(2, len(self.dataset))])

    def test_originals_labels_and_size_stay_fixed_across_epochs(self):
        before = copy.deepcopy(self.records)
        for epoch in range(3):
            self.dataset.set_epoch(epoch)
            self.assertEqual(len(self.dataset), 8)
            self.assertEqual([self.dataset[i] for i in range(2)], self.tokens)
            for index in range(2, len(self.dataset)):
                record = self.dataset.get_record(index)
                source = self.records[index % 2]
                self.assertEqual(record["labels"], source["labels"])
                self.assertEqual([t for t in record["text"].split()
                                  if t not in AEDA_PUNCTUATIONS], source["text"].split())
                self.assertEqual(self.dataset[index]["labels"], source["labels"])
        self.assertEqual(self.records, before)

    def test_access_order_and_global_rng_do_not_affect_variants(self):
        state = random.getstate()
        expected = {index: self.dataset[index] for index in range(8)}
        self.assertEqual({index: self.dataset[index] for index in reversed(range(8))},
                         expected)
        self.assertEqual(random.getstate(), state)

    def test_excluded_variants_fall_back_without_changing_epoch_length(self):
        records = [{"text": "단어", "labels": 1}]
        tokens = [{"input_ids": [1], "labels": 1}]
        excluded = [f"{punctuation} 단어" for punctuation in AEDA_PUNCTUATIONS]
        dataset = AedaEpochDataset(records, tokens, CharacterTokenizer(), 128,
                                   excluded_texts=excluded)
        self.assertEqual(len(dataset), 2)
        for epoch in range(3):
            dataset.set_epoch(epoch)
            self.assertEqual(dataset.get_record(1), records[0])


if __name__ == "__main__":
    unittest.main()
