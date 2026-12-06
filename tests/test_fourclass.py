from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from transformers import (AutoModelForSequenceClassification, PreTrainedTokenizerFast,
                          RobertaConfig, RobertaModel)

from train_4class import (FourClassEpochMetricsCallback, ID2LABEL, LABEL2ID, build_parser,
                         compute_metrics, load_records, main)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["comments", "hate"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


class FourClassTests(unittest.TestCase):
    def test_loader_keeps_labels_and_records_empty_rows_without_editing(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train.tsv"
            write_rows(path, [{"comments": label, "hate": label} for label in LABEL2ID]
                       + [{"comments": "  ", "hate": "offensive"}])
            before = path.read_bytes()
            excluded = []
            rows = load_records(path, excluded_rows=excluded)
            self.assertEqual([row["labels"] for row in rows], [0, 1, 2, 3])
            self.assertEqual(excluded, [{"tsv_line": 6, "original_label": "offensive",
                                         "reason": "empty_text"}])
            self.assertEqual(path.read_bytes(), before)
            for label in ("True", "False", "none", "hate"):
                write_rows(path, [{"comments": "text", "hate": label}])
                with self.subTest(label=label), self.assertRaisesRegex(ValueError, "normal/offensive"):
                    load_records(path)
            write_rows(path, [{"comments": "", "hate": "normal"}])
            with self.assertRaisesRegex(ValueError, "Empty dataset"):
                load_records(path)

    def test_metrics_distinguish_macro_weighted_and_all_four_classes(self):
        metrics = compute_metrics(SimpleNamespace(
            predictions=(np.eye(4)[[0, 1, 2, 0, 0]],), label_ids=np.array([0, 1, 2, 3, 3])))
        self.assertAlmostEqual(metrics["accuracy"], 3 / 5)
        self.assertAlmostEqual(metrics["macro_f1"], 0.625)
        self.assertAlmostEqual(metrics["weighted_f1"], 0.5)
        self.assertAlmostEqual(metrics["macro_precision"], 7 / 12)
        self.assertAlmostEqual(metrics["macro_recall"], 0.75)
        self.assertEqual(metrics["f1_L2_hate"], 0)
        self.assertNotIn("f1", metrics)
        self.assertFalse(any(key.startswith("support_") for key in metrics))
        missing = compute_metrics(SimpleNamespace(predictions=np.array([[1, 0, 0, 0]]),
                                                  label_ids=np.array([0])))
        self.assertEqual(missing["macro_f1"], 0.25)
        with self.assertRaisesRegex(ValueError, "four logits"):
            compute_metrics(SimpleNamespace(predictions=np.eye(3), label_ids=np.arange(3)))

    def test_defaults_and_train_evaluation_switches_match_existing_runs(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.data_dir.parts[-3:], ("data", "khaters", "fourclass"))
        self.assertEqual((args.epochs, args.batch_size, args.eval_batch_size), (50, 32, 32))
        self.assertEqual((args.learning_rate, args.max_length, args.seed), (2e-5, 128, 42))
        self.assertEqual(args.drop_count, 0)
        self.assertFalse(args.aeda)
        self.assertFalse(args.train_eval)
        self.assertTrue(args.early_stopping)
        self.assertEqual((args.min_epochs, args.early_stopping_patience), (10, 5))
        self.assertTrue(build_parser().parse_args(["--train-eval"]).train_eval)
        self.assertFalse(build_parser().parse_args(["--no-train-eval"]).train_eval)

    def test_callback_logs_all_classes_with_train_eval_on_or_off(self):
        raw = compute_metrics(SimpleNamespace(predictions=np.eye(4), label_ids=np.arange(4)))
        validation = {"eval_loss": 0.1, **{f"eval_{key}": value for key, value in raw.items()}}
        for enabled in (True, False):
            with self.subTest(train_eval=enabled):
                callback = FourClassEpochMetricsCallback(["original data"], train_eval=enabled)
                trainer = Mock()
                trainer.evaluate.return_value = {f"train_{key}": value for key, value in raw.items()}
                callback.set_trainer(trainer)
                with patch("wandb.run", object()), patch("wandb.log") as log, redirect_stdout(io.StringIO()):
                    callback.on_evaluate(None, SimpleNamespace(epoch=1), None, metrics=validation)
                    callback.on_evaluate(None, SimpleNamespace(epoch=1), None, metrics=validation)
                log.assert_called_once()
                logged = log.call_args.args[0]
                self.assertEqual(logged["eval/macro_f1"], 1)
                for label in LABEL2ID:
                    self.assertEqual(logged[f"eval/f1_{label}"], 1)
                self.assertEqual(trainer.evaluate.call_count, int(enabled))
                self.assertEqual("train/macro_f1" in logged, enabled)


class FourClassTrainingTests(unittest.TestCase):
    def test_offline_training_save_reload_reports_with_one_or_twelve_layers(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with tempfile.TemporaryDirectory(prefix="fourclass-smoke-") as temporary:
            root = Path(temporary)
            source, data = root / "source", root / "data"
            vocabulary = {word: index for index, word in enumerate(
                ["<s>", "<pad>", "</s>", "<unk>", "text", *LABEL2ID])}
            backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
            backend.pre_tokenizer = Whitespace()
            backend.post_processor = TemplateProcessing(single="<s> $A </s>",
                                                         special_tokens=[("<s>", 0), ("</s>", 2)])
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>",
                                               eos_token="</s>", pad_token="<pad>", unk_token="<unk>",
                                               model_max_length=32)
            tokenizer.save_pretrained(source)
            config = RobertaConfig(vocab_size=len(vocabulary), hidden_size=8, intermediate_size=16,
                                   num_attention_heads=2, num_hidden_layers=12,
                                   max_position_embeddings=34, num_labels=4,
                                   id2label=ID2LABEL, label2id=LABEL2ID)
            RobertaModel(config, add_pooling_layer=False).save_pretrained(source)
            rows = [{"comments": "text " + label, "hate": label} for label in LABEL2ID]
            write_rows(data / "train.tsv", rows * 2 + [{"comments": "", "hate": "offensive"}])
            write_rows(data / "validation.tsv", rows)
            # Any accidental use of held-out test labels must fail immediately.
            write_rows(data / "test.tsv", [{"comments": "untouched", "hate": "invalid"}])
            (data / "split_metadata.json").write_text(json.dumps({"split_seed": None}), encoding="utf-8")
            untouched = {path: path.read_bytes() for folder in (source, data)
                         for path in folder.iterdir() if path.is_file()}
            for count in (0, 11):
                final, checkpoints = root / f"model_{count}", root / f"checkpoints_{count}"
                arguments = ["--model-name", str(source), "--data-dir", str(data),
                             "--drop-count", str(count), "--epochs", "1", "--batch-size", "4",
                             "--eval-batch-size", "4", "--max-length", "16", "--no-wandb",
                             "--no-early-stopping", "--model-dir", str(final), "--output-dir", str(checkpoints)]
                if count == 0:
                    arguments.append("--train-eval")
                with self.subTest(drop_count=count), redirect_stdout(io.StringIO()):
                    main(arguments)
                    restored = AutoModelForSequenceClassification.from_pretrained(final, local_files_only=True).eval()
                    self.assertEqual(len(restored.roberta.encoder.layer), 12 - count)
                    self.assertEqual(restored.config.num_labels, 4)
                    self.assertEqual(restored.config.label2id, LABEL2ID)
                    self.assertEqual(restored.config.layer_pruning["retained_original_layers_1based"],
                                     list(range(1, 13 - count)))
                    with torch.inference_mode():
                        logits = restored(**tokenizer([row["comments"] for row in rows],
                                                      padding=True, return_tensors="pt")).logits.numpy()
                    self.assertEqual(logits.shape, (4, 4))
                    metadata = json.loads((final / "training_metadata.json").read_text(encoding="utf-8"))
                    self.assertEqual((metadata["task"], metadata["num_labels"]), ("four_class", 4))
                    self.assertEqual((metadata["source_train_rows"], metadata["original_train_rows"]), (9, 8))
                    self.assertEqual(metadata["excluded_rows"]["train"][0]["original_label"], "offensive")
                    self.assertEqual(metadata["train_eval"], count == 0)
                    self.assertEqual(metadata["best_epoch"], 1)
                    self.assertEqual(len(metadata["timing"]["epochs"]), 1)
                    self.assertGreater(metadata["timing"]["train_call_wall_seconds"], 0)
                    metrics = json.loads((final / "validation_metrics.json").read_text(encoding="utf-8"))
                    expected = compute_metrics(SimpleNamespace(predictions=logits, label_ids=np.arange(4)))
                    self.assertAlmostEqual(metrics["eval_macro_f1"], expected["macro_f1"])
                    details = json.loads((final / "validation_details.json").read_text(encoding="utf-8"))
                    self.assertEqual(np.array(details["confusion_matrix"]).shape, (4, 4))
                    self.assertEqual(details["confusion_matrix_order"], list(LABEL2ID))
                    report = (final / "training_report.md").read_text(encoding="utf-8")
                    self.assertIn("## 4분류 및 Encoder 설정", report)
                    self.assertIn("## Early stopping", report)
                    self.assertIn("빈 댓글 제외: 학습 1개", report)
                    for label in LABEL2ID:
                        self.assertIn(f"| {label} |", report)
                    self.assertEqual(report.count("| Macro F1 |"), 1)
                    self.assertNotIn("support_", report)
                    state = json.loads(next(checkpoints.glob("checkpoint-*/trainer_state.json")).read_text(encoding="utf-8"))
                    self.assertEqual(any("train_macro_f1" in entry for entry in state["log_history"]), count == 0)
                    with self.assertRaises(SystemExit):
                        main(arguments)
            for path, before in untouched.items():
                self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
