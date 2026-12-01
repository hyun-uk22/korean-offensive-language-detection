"""Epoch-dependent AEDA training data; evaluation uses fixed original data."""

import math
import random

from torch.utils.data import Dataset

from augmentation import insert_aeda_punctuation


class AedaEpochDataset(Dataset):
    """Original slots plus freshly sampled augmentation slots each epoch.

    Seed each slot by (seed, epoch, index) so shuffle order, prefetch, and repeat
    reads cannot change the variant assigned to that slot within an epoch.
    """

    def __init__(self, records, original_tokens, tokenizer, max_length, *,
                 seed=42, num_aug=1, punctuation_ratio=0.3, excluded_texts=()):
        if isinstance(num_aug, bool) or not isinstance(num_aug, int) or num_aug < 1:
            raise ValueError("AEDA num_aug must be a positive integer")
        if not math.isfinite(punctuation_ratio) or not 0 < punctuation_ratio <= 1:
            raise ValueError("AEDA punctuation_ratio must be in (0, 1]")
        if not records or len(records) != len(original_tokens):
            raise ValueError("AEDA requires nonempty records and matching original tokens")
        self.records = list(records)
        self.original_tokens = original_tokens
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.seed = seed
        self.num_aug = num_aug
        self.punctuation_ratio = punctuation_ratio
        self.epoch = 0
        self.excluded_texts = {record["text"] for record in self.records} | set(excluded_texts)

    def __len__(self):
        return len(self.records) * (1 + self.num_aug)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def get_record(self, index):
        """Expose the exact text/label assigned to a slot for inspection."""
        if index < 0 or index >= len(self):
            raise IndexError(index)
        source = self.records[index % len(self.records)]
        if index < len(self.records):
            return dict(source)
        rng = random.Random(f"aeda:{self.seed}:{self.epoch}:{index}")
        for _ in range(10):
            text = insert_aeda_punctuation(source["text"], rng=rng,
                                          punctuation_ratio=self.punctuation_ratio)
            if text not in self.excluded_texts:
                return {**source, "text": text}
        # Preserve the label and fixed epoch length if no acceptable variant
        # exists (e.g. all punctuation variants of a one-word text are excluded).
        return dict(source)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if index < len(self.records):
            return dict(self.original_tokens[index])
        record = self.get_record(index)
        encoded = self.tokenizer(record["text"], truncation=True,
                                 max_length=self.max_length)
        return {**encoded, "labels": record["labels"]}
