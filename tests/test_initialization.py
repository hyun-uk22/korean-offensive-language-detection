from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import (AutoModelForSequenceClassification, PreTrainedTokenizerFast,
                          RobertaConfig, RobertaForSequenceClassification)

from train_topdrop import build_parser, initialize_binary_model, main, prune_top_layers


def create_source(path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing

    vocabulary = {word: index for index, word in enumerate(
        ["<s>", "<pad>", "</s>", "<unk>", "text", "normal", "hate"])}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(single="<s> $A </s>",
                                                 special_tokens=[("<s>", 0), ("</s>", 2)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>", eos_token="</s>",
                                       pad_token="<pad>", unk_token="<unk>", model_max_length=32)
    tokenizer.save_pretrained(path)
    config = RobertaConfig(vocab_size=len(vocabulary), hidden_size=8, intermediate_size=16,
                           num_attention_heads=2, num_hidden_layers=12,
                           max_position_embeddings=34, num_labels=2,
                           hidden_dropout_prob=0, attention_probs_dropout_prob=0,
                           id2label={0: "False", 1: "True"}, label2id={"False": 0, "True": 1})
    torch.manual_seed(7)
    model = RobertaForSequenceClassification(config)
    # Mark every source parameter, including biases and LayerNorm, so accidental
    # reuse of a saved classifier or Encoder cannot pass equality checks.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.25)
    model.save_pretrained(path)
    return model, tokenizer


class InitializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def assert_same_state(self, first, second):
        self.assertEqual(set(first.state_dict()), set(second.state_dict()))
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)

    def test_random_mode_needs_only_config_and_never_loads_checkpoint_weights(self):
        with tempfile.TemporaryDirectory(prefix="random-config-only-") as temporary:
            source, _ = create_source(Path(temporary) / "source")
            config_only = Path(temporary) / "config_only"
            source.config.save_pretrained(config_only)
            with patch("transformers.AutoModelForSequenceClassification.from_pretrained",
                       side_effect=AssertionError("Must not load model weights")), \
                 patch("transformers.AutoModel.from_pretrained",
                       side_effect=AssertionError("Must not load backbone weights")):
                model, info = initialize_binary_model(str(config_only), "random", 42, local_files_only=True)
            self.assertEqual(info["components"], dict.fromkeys(("embeddings", "encoder", "classifier"), "random"))
            self.assertFalse(torch.equal(model.roberta.embeddings.word_embeddings.weight,
                                         source.roberta.embeddings.word_embeddings.weight))
            torch.testing.assert_close(model.roberta.embeddings.word_embeddings.weight[1], torch.zeros(8))
            torch.testing.assert_close(model.roberta.embeddings.LayerNorm.weight, torch.ones(8))
            torch.testing.assert_close(model.classifier.dense.bias, torch.zeros(8))
            self.assertGreater(model.classifier.dense.weight.std().item(), 0)

    def test_paired_models_differ_only_in_full_embedding_module_at_both_depths(self):
        with tempfile.TemporaryDirectory(prefix="paired-initialization-") as temporary:
            path = Path(temporary) / "source"
            source, _ = create_source(path)
            originals = {file: file.read_bytes() for file in path.iterdir() if file.is_file()}
            for count in (0, 11):
                with self.subTest(drop_count=count):
                    random, _ = initialize_binary_model(str(path), "random", 42, local_files_only=True)
                    random_next = torch.rand(5)
                    embeddings, info = initialize_binary_model(str(path), "embeddings-only", 42, local_files_only=True)
                    embeddings_next = torch.rand(5)
                    prune_top_layers(random, count)
                    prune_top_layers(embeddings, count)
                    self.assert_same_state(embeddings.roberta.embeddings, source.roberta.embeddings)
                    self.assert_same_state(random.roberta.encoder, embeddings.roberta.encoder)
                    self.assert_same_state(random.classifier, embeddings.classifier)
                    torch.testing.assert_close(random_next, embeddings_next, rtol=0, atol=0)
                    self.assertFalse(torch.equal(embeddings.classifier.dense.weight, source.classifier.dense.weight))
                    self.assertFalse(torch.equal(embeddings.roberta.encoder.layer[0].attention.self.query.weight,
                                                 source.roberta.encoder.layer[0].attention.self.query.weight))
                    self.assertTrue(all(parameter.requires_grad for parameter in embeddings.parameters()))
                    self.assertEqual(info["components"]["embeddings"], "source_checkpoint")
                    self.assertEqual(len(embeddings.roberta.encoder.layer), 12 - count)
            for file, content in originals.items():
                self.assertEqual(file.read_bytes(), content)

    def test_default_preserves_saved_weights_and_random_modes_reproduce_by_seed(self):
        with tempfile.TemporaryDirectory(prefix="initialization-seed-") as temporary:
            path = Path(temporary) / "source"
            source, _ = create_source(path)
            default, info = initialize_binary_model(str(path), "pretrained", 42, local_files_only=True)
            self.assert_same_state(default, source)
            self.assertEqual(info["mode"], "pretrained")
            for mode in ("random", "embeddings-only", "encoder-only"):
                first, _ = initialize_binary_model(str(path), mode, 42, local_files_only=True)
                second, _ = initialize_binary_model(str(path), mode, 42, local_files_only=True)
                self.assert_same_state(first, second)
                changed, _ = initialize_binary_model(str(path), mode, 43, local_files_only=True)
                self.assertFalse(torch.equal(first.classifier.dense.weight, changed.classifier.dense.weight))

    def test_encoder_only_copies_encoder_and_keeps_embeddings_and_head_random_at_both_depths(self):
        with tempfile.TemporaryDirectory(prefix="encoder-only-initialization-") as temporary:
            path = Path(temporary) / "source"
            source, _ = create_source(path)
            for count in (0, 11):
                with self.subTest(drop_count=count):
                    random, _ = initialize_binary_model(str(path), "random", 42, local_files_only=True)
                    random_next = torch.rand(5)
                    encoder, info = initialize_binary_model(str(path), "encoder-only", 42, local_files_only=True)
                    encoder_next = torch.rand(5)
                    # Compare every Encoder tensor, including FFN and LayerNorm,
                    # before pruning; then check each retained layer after pruning.
                    self.assert_same_state(encoder.roberta.encoder, source.roberta.encoder)
                    self.assert_same_state(encoder.roberta.embeddings, random.roberta.embeddings)
                    self.assert_same_state(encoder.classifier, random.classifier)
                    torch.testing.assert_close(encoder_next, random_next, rtol=0, atol=0)
                    self.assertEqual(info["components"], {"embeddings": "random",
                                                         "encoder": "source_checkpoint", "classifier": "random"})
                    self.assertTrue(all(parameter.requires_grad for parameter in encoder.parameters()))
                    self.assertFalse(torch.equal(encoder.roberta.embeddings.LayerNorm.weight,
                                                 source.roberta.embeddings.LayerNorm.weight))
                    self.assertFalse(torch.equal(encoder.classifier.dense.weight, source.classifier.dense.weight))
                    prune_top_layers(encoder, count)
                    for index, layer in enumerate(encoder.roberta.encoder.layer):
                        self.assert_same_state(layer, source.roberta.encoder.layer[index])
                    self.assertEqual(len(encoder.roberta.encoder.layer), 12 - count)

    def test_cli_modes_are_binary_only_and_invalid_or_pruned_sources_are_rejected(self):
        from train_3class import build_parser as threeclass_parser
        from train_4class import build_parser as fourclass_parser

        self.assertEqual(build_parser().parse_args([]).init_mode, "pretrained")
        for mode in ("pretrained", "random", "embeddings-only", "encoder-only"):
            self.assertEqual(build_parser().parse_args(["--init-mode", mode]).init_mode, mode)
        for parser, flags in ((build_parser(), ["--init-mode", "invalid"]),
                              (threeclass_parser(), ["--init-mode", "random"]),
                              (fourclass_parser(), ["--init-mode", "random"]),
                              (threeclass_parser(), ["--init-mode", "encoder-only"]),
                              (fourclass_parser(), ["--init-mode", "encoder-only"])):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(flags)
        with tempfile.TemporaryDirectory(prefix="invalid-init-source-") as temporary:
            path = Path(temporary) / "source"
            model, _ = create_source(path)
            prune_top_layers(model, 11)
            model.save_pretrained(path)
            for mode in ("random", "embeddings-only", "encoder-only"):
                with self.assertRaisesRegex(ValueError, "12-layer"):
                    initialize_binary_model(str(path), mode, 42, local_files_only=True)

    def test_all_initialization_training_runs_save_reload_and_update_all_components(self):
        with tempfile.TemporaryDirectory(prefix="initialization-training-") as temporary:
            root = Path(temporary)
            source_path, data = root / "source", root / "data"
            _, tokenizer = create_source(source_path)
            data.mkdir()
            rows = "comments\thate\ntext normal\tFalse\ntext hate\tTrue\n"
            for split in ("train", "validation"):
                (data / f"{split}.tsv").write_text(rows, encoding="utf-8")
            (data / "test.tsv").write_text("Not a valid dataset: must never be read", encoding="utf-8")
            originals = {file: file.read_bytes() for folder in (source_path, data)
                         for file in folder.iterdir() if file.is_file()}
            inputs = tokenizer(["text normal", "text hate"], padding=True, return_tensors="pt")
            for mode in ("random", "embeddings-only", "encoder-only"):
                for count in (0, 11):
                    with self.subTest(mode=mode, drop_count=count):
                        before, _ = initialize_binary_model(str(source_path), mode, 42, local_files_only=True)
                        prune_top_layers(before, count)
                        final, checkpoints = root / f"{mode}_{count}", root / f"checkpoints_{mode}_{count}"
                        arguments = ["--model-name", str(source_path), "--data-dir", str(data),
                                     "--init-mode", mode, "--drop-count", str(count), "--epochs", "1",
                                     "--batch-size", "2", "--eval-batch-size", "2", "--max-length", "16",
                                     "--no-wandb", "--no-early-stopping", "--learning-rate", "0.001",
                                     "--model-dir", str(final), "--output-dir", str(checkpoints)]
                        with redirect_stdout(io.StringIO()):
                            main(argv=arguments)
                        restored = AutoModelForSequenceClassification.from_pretrained(final, local_files_only=True).eval()
                        self.assertEqual(len(restored.roberta.encoder.layer), 12 - count)
                        for component in ("roberta.embeddings.word_embeddings.weight",
                                          "roberta.encoder.layer.0.attention.self.query.weight",
                                          "classifier.dense.weight"):
                            self.assertFalse(torch.equal(before.state_dict()[component], restored.state_dict()[component]), component)
                        metadata = json.loads((final / "training_metadata.json").read_text(encoding="utf-8"))
                        self.assertEqual(metadata["weight_initialization"], restored.config.weight_initialization)
                        self.assertEqual(metadata["init_mode"], mode)
                        self.assertFalse(metadata["train_eval"])
                        self.assertEqual(metadata["best_epoch"], 1)
                        self.assertGreater(metadata["timing"]["train_call_wall_seconds"], 0)
                        self.assertEqual(len(metadata["timing"]["epochs"]), 1)
                        report = (final / "training_report.md").read_text(encoding="utf-8")
                        self.assertIn(f"초기화 방식: `{mode}`", report)
                        self.assertIn("임베딩 LayerNorm", report)
                        self.assertIn("동결 없음", report)
                        with torch.inference_mode():
                            logits = restored(**inputs).logits
                        self.assertEqual(tuple(logits.shape), (2, 2))
                        self.assertTrue(torch.isfinite(logits).all())
                        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                            main(argv=arguments)
            for file, content in originals.items():
                self.assertEqual(file.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
