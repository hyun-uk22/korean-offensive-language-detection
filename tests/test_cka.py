import unittest

import numpy as np
import torch

from analyze_cka import clean_json, linear_cka, rank_candidates


class CkaTests(unittest.TestCase):
    def test_matches_feature_space_linear_cka(self):
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(2, 30, 8))
        xc, yc = x - x.mean(0), y - y.mean(0)
        expected = np.linalg.norm(xc.T @ yc) ** 2 / (
            np.linalg.norm(xc.T @ xc) * np.linalg.norm(yc.T @ yc))
        actual, _ = linear_cka(np.stack([x, y]))
        np.testing.assert_allclose(actual[0, 1], expected, atol=1e-12)
        np.testing.assert_allclose(np.diag(actual), 1, atol=1e-12)

    def test_debiased_matches_direct_unbiased_hsic_formula(self):
        rng = np.random.default_rng(4)
        x, y = rng.normal(size=(2, 25, 10))
        def hsic(a, b):
            k, l = a @ a.T, b @ b.T
            np.fill_diagonal(k, 0)
            np.fill_diagonal(l, 0)
            n = len(k)
            return ((k * l).sum() + k.sum() * l.sum() / ((n - 1) * (n - 2))
                    - 2 * np.dot(k.sum(0), l.sum(0)) / (n - 2)) / (n * (n - 3))
        expected = hsic(x, y) / np.sqrt(hsic(x, x) * hsic(y, y))
        actual, _ = linear_cka(np.stack([x, y]), debiased=True)
        np.testing.assert_allclose(actual[0, 1], expected, atol=1e-12)

    def test_translation_scaling_rotation_and_shared_sample_order(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(40, 8))
        q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        y = x @ q * 5 + 3
        features = np.stack([x, y])
        for debiased in (False, True):
            matrix, _ = linear_cka(features, debiased=debiased)
            np.testing.assert_allclose(matrix, 1, atol=1e-12)
            shuffled, _ = linear_cka(features[:, rng.permutation(40)], debiased=debiased)
            np.testing.assert_allclose(matrix, shuffled, atol=1e-12)

    def test_constant_representations_are_undefined(self):
        rng = np.random.default_rng(0)
        features = np.stack([np.ones((20, 4)), rng.normal(size=(20, 4))])
        for debiased in (False, True):
            matrix, ratios = linear_cka(features, debiased=debiased)
            self.assertTrue(np.isnan(matrix[0]).all())
            self.assertEqual(ratios[0], 0)
            self.assertEqual(clean_json(matrix)[0], [None, None])

    def test_candidate_uses_later_layer_and_worst_class_similarity(self):
        all_scores = np.array([[1, .99, .1], [.99, 1, .95], [.1, .95, 1]])
        true_scores = all_scores.copy()
        true_scores[0, 1] = true_scores[1, 0] = .2
        ranked = rank_candidates({"all": all_scores, "false": all_scores, "true": true_scores})
        self.assertEqual([row["remove_layer"] for row in ranked], [3, 2])
        self.assertEqual(ranked[0]["predecessor_layer"], 2)
        self.assertEqual(ranked[1]["score"], .2)

    def test_rejects_insufficient_examples_and_nonfinite_features(self):
        with self.assertRaises(ValueError):
            linear_cka(np.ones((2, 3, 4)), debiased=True)
        with self.assertRaises(ValueError):
            linear_cka(torch.full((2, 10, 4), float("nan")))


if __name__ == "__main__":
    unittest.main()
