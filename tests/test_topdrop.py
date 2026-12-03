from contextlib import redirect_stderr
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import AutoModelForSequenceClassification, RobertaConfig, RobertaForSequenceClassification

from train_topdrop import (build_parser, main, prune_layers, prune_top_layers,
                          resolve_layer_selection, retained_original_layers)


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
                self.assertFalse(args.train_eval)
        defaults = build_parser().parse_args([])
        self.assertEqual(defaults.drop_count, 0)
        self.assertEqual(defaults.epochs, 50)
        self.assertEqual(build_parser(drop_count=0).parse_args([]).drop_count, 0)

    def test_cli_rejects_invalid_counts_before_training(self):
        for value in ("-1", "12", "13", "1.5", "abc"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    build_parser().parse_args(["--drop-count", value])
                self.assertEqual(raised.exception.code, 2)

    def test_selected_layers_retain_original_modules_and_reload_identically(self):
        inputs = dict(input_ids=torch.tensor([[0, 5, 6, 2]]), attention_mask=torch.ones(1, 4, dtype=torch.long))
        with tempfile.TemporaryDirectory(prefix="selected-layer-reload-") as temporary:
            for removed in ([2], [6], [7], [3, 6], [1, 5, 12], list(range(1, 12))):
                with self.subTest(removed=removed):
                    model = tiny_roberta().eval()
                    originals = list(model.roberta.encoder.layer)
                    classifier, embeddings = model.classifier, model.roberta.embeddings
                    metadata = prune_layers(model, removed)
                    kept = [number for number in range(1, 13) if number not in removed]
                    self.assertEqual(metadata["strategy"], "specified")
                    self.assertEqual(metadata["removed_original_layers_1based"], removed)
                    self.assertEqual(metadata["retained_original_layers_1based"], kept)
                    self.assertEqual(len(model.roberta.encoder.layer), len(kept))
                    self.assertIs(model.classifier, classifier)
                    self.assertIs(model.roberta.embeddings, embeddings)
                    for new_index, original_number in enumerate(kept):
                        self.assertIs(model.roberta.encoder.layer[new_index], originals[original_number - 1])
                        self.assertEqual(model.roberta.encoder.layer[new_index].attention.self.layer_idx, new_index)
                    with torch.inference_mode():
                        before = model(**inputs).logits
                    path = Path(temporary) / "_".join(map(str, removed))
                    model.save_pretrained(path)
                    restored = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
                    self.assertEqual(restored.config.layer_pruning, metadata)
                    with torch.inference_mode():
                        after = restored(**inputs).logits
                    torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_cli_selected_layers_validation_and_compatibility_entry_point(self):
        args = build_parser().parse_args(["--drop-layers", "6", "3"])
        selection = resolve_layer_selection(args.drop_count, args.drop_layers)
        self.assertEqual(selection["removed_layers"], [3, 6])
        self.assertEqual(selection["drop_count"], 2)
        self.assertEqual(selection["run_tag"], "drop_layers_03_06")
        for flags in (["--drop-count", "1", "--drop-layers", "6"], ["--drop-count", "0", "--drop-layers", "6"],
                      ["--drop-layers"], ["--drop-layers", "0"], ["--drop-layers", "13"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                build_parser().parse_args(flags)
        for invalid in ([6, 6], [True], [0], [13], [1.5], ["6"], list(range(1, 13))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                prune_layers(tiny_roberta(), invalid)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(drop_count=0, argv=["--drop-layers", "6"])

    def test_binary_training_entry_point_saves_selected_layer_metadata(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing
        from transformers import PreTrainedTokenizerFast

        with tempfile.TemporaryDirectory(prefix="selected-layer-training-") as temporary:
            root = Path(temporary)
            source, data = root / "source", root / "data"
            backend = Tokenizer(WordLevel({word: index for index, word in enumerate(
                ["<s>", "<pad>", "</s>", "<unk>", "댓글", "일반", "혐오"])}, unk_token="<unk>"))
            backend.pre_tokenizer = Whitespace()
            backend.post_processor = TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>", eos_token="</s>",
                                               pad_token="<pad>", unk_token="<unk>", model_max_length=32)
            tokenizer.save_pretrained(source)
            tiny_roberta().save_pretrained(source)
            originals = {path.name: path.read_bytes() for path in source.iterdir() if path.is_file()}
            data.mkdir()
            for split in ("train", "validation"):
                (data / f"{split}.tsv").write_text("comments\thate\n댓글 일반\tFalse\n댓글 혐오\tTrue\n", encoding="utf-8")
            final = root / "final"
            with redirect_stdout(io.StringIO()):
                main(argv=["--drop-layers", "7", "--model-name", str(source), "--data-dir", str(data),
                           "--model-dir", str(final), "--output-dir", str(root / "checkpoints"),
                           "--epochs", "1", "--batch-size", "2", "--max-length", "16",
                           "--no-early-stopping", "--no-wandb"])
            metadata = json.loads((final / "training_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["drop_layers"], [7])
            self.assertEqual(metadata["drop_count"], 1)
            self.assertEqual(metadata["drop_strategy"], "specified")
            restored = AutoModelForSequenceClassification.from_pretrained(final, local_files_only=True)
            self.assertEqual(len(restored.roberta.encoder.layer), 11)
            self.assertEqual(restored.config.layer_pruning["removed_original_layers_1based"], [7])
            report = (final / "training_report.md").read_text(encoding="utf-8")
            self.assertIn("제거한 원래 층 번호: [7]", report)
            for name, content in originals.items():
                self.assertEqual((source / name).read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
