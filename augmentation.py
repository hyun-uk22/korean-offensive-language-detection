"""Model-free AEDA augmentation for labeled training records."""

import math
import random
import re


AEDA_PUNCTUATIONS = (".", ",", "!", "?", ";", ":")


def insert_aeda_punctuation(text, *, rng, punctuation_ratio=0.3):
    """Insert punctuation without changing original characters or word order."""
    starts = [match.start() for match in re.finditer(r"\S+", text)]
    if not starts:
        return text
    max_insertions = min(len(starts), int(punctuation_ratio * len(starts) + 1))
    positions = rng.sample(starts, rng.randint(1, max_insertions))
    variant = text
    for position in sorted(positions, reverse=True):
        variant = (variant[:position] + rng.choice(AEDA_PUNCTUATIONS)
                   + " " + variant[position:])
    return variant


def augment_aeda(records, *, seed=42, num_aug=1, punctuation_ratio=0.3,
                 excluded_texts=()):
    """Keep originals and append up to num_aug variants per training record.

    Following AEDA's reference implementation, randomly insert between 1 and
    int(ratio * word_count + 1) punctuation tokens before distinct words, capped
    at word_count. Preserve the original characters, whitespace, and labels.
    Skip duplicates and any supplied held-out text. A local RNG leaves training's
    random state unchanged. Call only on the training split, before tokenization.
    """
    if isinstance(num_aug, bool) or not isinstance(num_aug, int) or num_aug < 1:
        raise ValueError("AEDA num_aug must be a positive integer")
    if not math.isfinite(punctuation_ratio) or not 0 < punctuation_ratio <= 1:
        raise ValueError("AEDA punctuation_ratio must be in (0, 1]")

    originals = list(records)
    augmented = list(originals)
    seen = {record["text"] for record in originals} | set(excluded_texts)
    rng = random.Random(seed)
    for record in originals:
        text = record["text"]
        for _ in range(num_aug):
            variant = insert_aeda_punctuation(text, rng=rng,
                                              punctuation_ratio=punctuation_ratio)
            if variant in seen:
                continue
            seen.add(variant)
            augmented.append({**record, "text": variant})
    return augmented
