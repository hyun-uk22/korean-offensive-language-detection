from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import AutoModelForSequenceClassification, RobertaConfig, RobertaForSequenceClassification

from train_topdrop import build_parser, prune_top_layers, retained_original_layers


def tiny_roberta():
    return RobertaForSequenceClassification(RobertaConfig(
        vocab_size=20, hidden_size=16, intermediate_size=32,
        num_attention_heads=2, num_hidden_layers=12, max_position_embeddings=64,
        hidden_dropout_prob=0, attention_probs_dropout_prob=0, num_labels=2,
        id2label={0: "False", 1: "True"}, label2id={"False": 0, "True": 1},
    ))


class TopDropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_every_count_retains_correct_original_weights_and_at_least_one_layer(self):
        for count in range(12):
            with self.subTest(drop_count=count):
                model = tiny_roberta()
                original = list(model.roberta.encoder.layer)
                classifier, embeddings = model.classifier, model.roberta.embeddings
                info = prune_top_layers(model, count)
                kept = 12 - count
                self.assertEqual(info["drop_count"], count)
                self.assertEqual(model.config.num_hidden_layers, kept)
                self.assertEqual(len(model.roberta.encoder.layer), kept)
                self.assertGreaterEqual(kept, 1)
                self.assertEqual(info["retained_original_layers_1based"], list(range(1, kept + 1)))
                self.assertEqual(info["removed_original_layers_1based"], list(range(kept + 1, 13)))
                for index, layer in enumerate(model.roberta.encoder.layer):
                    self.assertIs(layer, original[index])
                    self.assertEqual(layer.attention.self.layer_idx, index)
                self.assertIs(model.classifier, classifier)
                self.assertIs(model.roberta.embeddings, embeddings)
                removed = sum(p.numel() for layer in original[kept:] for p in layer.parameters())
                self.assertEqual(info["parameters_before"] - info["parameters_after"], removed)

    def test_zero_drop_has_identical_outputs_to_unmodified_model(self):
        model = tiny_roberta().eval()
        inputs = dict(input_ids=torch.tensor([[0, 5, 6, 2]]), attention_mask=torch.ones(1, 4, dtype=torch.long))
        with torch.inference_mode():
            before = model(**inputs).logits
        info = prune_top_layers(model, 0)
        with torch.inference_mode():
            after = model(**inputs).logits
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        self.assertEqual(info["parameters_before"], info["parameters_after"])

    def test_all_counts_save_reload_and_preserve_predictions(self):
        inputs = dict(input_ids=torch.tensor([[0, 5, 6, 2]]), attention_mask=torch.ones(1, 4, dtype=torch.long))
        with tempfile.TemporaryDirectory(prefix="topdrop-reload-test-") as temporary:
            for count in range(12):
                with self.subTest(drop_count=count):
                    model = tiny_roberta().eval()
                    prune_top_layers(model, count)
                    with torch.inference_mode():
                        before = model(**inputs, output_hidden_states=True)
                    self.assertEqual(len(before.hidden_states), 13 - count)
                    path = Path(temporary) / str(count)
                    model.save_pretrained(path)
                    restored = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
                    self.assertEqual(restored.config.num_hidden_layers, 12 - count)
                    self.assertEqual(restored.config.layer_pruning["drop_count"], count)
                    with torch.inference_mode():
                        after = restored(**inputs).logits
                    torch.testing.assert_close(before.logits, after, rtol=0, atol=0)

    def test_rejects_counts_that_would_remove_all_layers_or_invalid_types(self):
        for count in (-1, 12, 13, True, 1.5, "1"):
            with self.subTest(count=count), self.assertRaises(ValueError):
                retained_original_layers(count)

    def test_refuses_pruned_source_for_sequential_further_training(self):
        model = tiny_roberta()
        prune_top_layers(model, 1)
        with self.assertRaisesRegex(ValueError, "12-layer"):
            prune_top_layers(model, 1)
        baseline = tiny_roberta()
        prune_top_layers(baseline, 0)
        with self.assertRaisesRegex(ValueError, "pruning metadata"):
            prune_top_layers(baseline, 1)

    def test_cli_accepts_each_drop_count_and_preserves_training_defaults(self):
        for count in range(12):
            with self.subTest(count=count):
                args = build_parser().parse_args(["--drop-count", str(count), "--epochs", "50"])
                self.assertEqual(args.drop_count, count)
                self.assertEqual(args.epochs, 50)
                self.assertEqual(args.batch_size, 32)
                self.assertEqual(args.learning_rate, 2e-5)
                self.assertEqual(args.max_length, 128)
                self.assertEqual(args.seed, 42)
                self.assertFalse(args.aeda)
        defaults = build_parser().parse_args([])
        self.assertEqual(defaults.drop_count, 0)
        self.assertEqual(defaults.epochs, 1)
        self.assertEqual(build_parser(drop_count=0).parse_args([]).drop_count, 0)

    def test_cli_rejects_invalid_counts_before_training(self):
        for value in ("-1", "12", "13", "1.5", "abc"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    build_parser().parse_args(["--drop-count", value])
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
