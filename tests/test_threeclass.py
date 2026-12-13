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

from preprocessing.data_preprocessing import read_dataset, split_dataset
from preprocessing.data_preprocessing_3class import ID2LABEL, LABEL2ID, prepare_dataset
from train_3class import (ThreeClassEpochMetricsCallback, build_parser, compute_metrics,
                         load_records, main as train_main)
from test_3class import main as evaluate_main


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["comments", "hate"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


class ThreeClassTests(unittest.TestCase):
    def test_preprocessing_matches_binary_row_order_and_preserves_originals(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = [{"comments": f"문장 {index}", "hate": ID2LABEL[index % 3]} for index in range(30)]
            write_rows(root / "labeled/train.tsv", raw[:24])
            write_rows(root / "labeled/dev.tsv", raw[24:])
            (root / "test.no_label.tsv").write_text("original test", encoding="utf-8")
            original = {path: path.read_bytes() for path in root.rglob("*.tsv")}
            out = root / "preprocessed_3class"
            metadata = prepare_dataset(root, out)
            self.assertEqual(metadata["split_seed"], 42)
            binary_rows = read_dataset(root / "labeled/train.tsv")[1] + read_dataset(root / "labeled/dev.tsv")[1]
            expected = split_dataset(binary_rows, 42)
            for name, rows in expected.items():
                actual = load_records(out / f"{name}.tsv")
                self.assertEqual([record["text"] for record in actual], [row["comments"] for row in rows])
                self.assertEqual([record["labels"] == 2 for record in actual], [row["hate"] == "True" for row in rows])
            self.assertEqual(prepare_dataset(root, out), metadata)
            for path, content in original.items():
                self.assertEqual(path.read_bytes(), content)
            with self.assertRaises(FileExistsError):
                prepare_dataset(root, out, seed=43)
            for target in (root, root / "labeled", root / "preprocessed", root / "labeled/nested"):
                with self.subTest(target=target), self.assertRaises(ValueError):
                    prepare_dataset(root, target)

    def test_loader_preserves_classes_and_rejects_binary_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.tsv"
            write_rows(path, [{"comments": label, "hate": label} for label in LABEL2ID])
            self.assertEqual([row["labels"] for row in load_records(path)], [0, 1, 2])
            write_rows(path, [{"comments": "문장", "hate": "False"}])
            with self.assertRaisesRegex(ValueError, "none/offensive/hate"):
                load_records(path)

    def test_macro_and_per_class_metrics_include_all_three_labels(self):
        logits = np.eye(3)[[0, 1, 2, 0, 2, 2]]
        metrics = compute_metrics(SimpleNamespace(predictions=(logits,), label_ids=np.array([0, 1, 2, 0, 1, 2])))
        self.assertAlmostEqual(metrics["macro_f1"], 37 / 45)
        for ambiguous_name in ("f1", "precision", "recall"):
            self.assertNotIn(ambiguous_name, metrics)
        self.assertAlmostEqual(metrics["macro_precision"], 8 / 9)
        self.assertAlmostEqual(metrics["macro_recall"], 5 / 6)
        self.assertAlmostEqual(metrics["f1_offensive"], 2 / 3)
        for label in LABEL2ID:
            self.assertNotIn(f"support_{label}", metrics)
        missing = compute_metrics(SimpleNamespace(predictions=np.array([[1, 0, 0], [1, 0, 0]]),
                                                  label_ids=np.array([0, 0])))
        self.assertAlmostEqual(missing["macro_f1"], 1 / 3)

    def test_callback_logs_named_metrics_and_each_class_without_duplicate_f1(self):
        raw = compute_metrics(SimpleNamespace(predictions=np.eye(3), label_ids=np.array([0, 1, 2])))
        train_metrics = {f"train_{key}": value for key, value in raw.items()}
        train_metrics["train_loss"] = 0.1
        eval_metrics = {f"eval_{key}": value for key, value in raw.items()}
        eval_metrics["eval_loss"] = 0.2
        callback = ThreeClassEpochMetricsCallback(["original train data"])
        trainer = Mock()
        callback.set_trainer(trainer)
        state = SimpleNamespace(epoch=1)

        def evaluate(**kwargs):
            # Trainer's nested evaluation fires the same callback: it must not recurse.
            callback.on_evaluate(None, state, None, metrics=eval_metrics)
            return train_metrics

        trainer.evaluate.side_effect = evaluate
        output = io.StringIO()
        with patch("wandb.run", object()), patch("wandb.log") as log, redirect_stdout(output):
            callback.on_evaluate(None, state, None, metrics=eval_metrics)
            callback.on_evaluate(None, state, None, metrics=eval_metrics)
            trainer.evaluate.assert_called_once_with(eval_dataset=callback.train_dataset, metric_key_prefix="train")
            log.assert_called_once()
            logged = log.call_args.args[0]
        for prefix in ("train", "eval"):
            for metric in ("macro_precision", "macro_recall", "macro_f1", "weighted_f1",
                           "f1_none", "f1_offensive", "f1_hate"):
                self.assertIn(f"{prefix}/{metric}", logged)
            self.assertNotIn(f"{prefix}/f1", logged)
            for label in LABEL2ID:
                self.assertNotIn(f"{prefix}/support_{label}", logged)
        self.assertIn("f1_offensive=1.0000", output.getvalue())

    def test_cli_keeps_baseline_training_defaults_and_uses_separate_data(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.data_dir.name, "preprocessed_3class")
        self.assertEqual((args.epochs, args.batch_size, args.eval_batch_size), (50, 32, 32))
        self.assertEqual((args.learning_rate, args.max_length, args.seed), (2e-5, 128, 42))
        self.assertFalse(args.aeda)
        self.assertFalse(args.train_eval)
        self.assertEqual(args.drop_count, 0)


class ThreeClassTrainingSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_offline_training_pruning_save_reload_report_and_evaluation(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing

        with tempfile.TemporaryDirectory(prefix="threeclass-smoke-") as temporary:
            root = Path(temporary)
            source, data = root / "source", root / "data"
            vocabulary = {word: index for index, word in enumerate(
                ["<s>", "<pad>", "</s>", "<unk>", "문장", "일반", "공격", "혐오"])}
            backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
            backend.pre_tokenizer = Whitespace()
            backend.post_processor = TemplateProcessing(single="<s> $A </s>",
                                                         special_tokens=[("<s>", 0), ("</s>", 2)])
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>",
                                               eos_token="</s>", pad_token="<pad>", unk_token="<unk>",
                                               model_max_length=32)
            tokenizer.save_pretrained(source)
            config = RobertaConfig(vocab_size=8, hidden_size=8, intermediate_size=16,
                                   num_attention_heads=2, num_hidden_layers=12,
                                   max_position_embeddings=34, num_labels=3,
                                   id2label=ID2LABEL, label2id=LABEL2ID)
            RobertaModel(config, add_pooling_layer=False).save_pretrained(source)
            rows = [{"comments": f"문장 {word}", "hate": label}
                    for label, word in zip(LABEL2ID, ("일반", "공격", "혐오"))]
            write_rows(data / "train.tsv", rows * 2)
            write_rows(data / "validation.tsv", rows)
            # Training must not open this deliberately invalid held-out test file.
            write_rows(data / "test.tsv", [{"comments": "test untouched", "hate": "invalid"}])
            (data / "split_metadata.json").write_text(json.dumps({"split_seed": 42}), encoding="utf-8")
            untouched = {path: path.read_bytes() for path in source.iterdir() if path.is_file()}
            for drop_count, drop_layers in ((0, None), (11, None), (2, [3, 6])):
                final, checkpoints = root / f"model_{drop_count}", root / f"checkpoints_{drop_count}"
                arguments = ["--model-name", str(source), "--data-dir", str(data),
                             "--epochs", "1", "--batch-size", "3", "--eval-batch-size", "3", "--max-length", "16",
                             "--model-dir", str(final), "--output-dir", str(checkpoints), "--no-wandb",
                             "--no-early-stopping"]
                arguments += (["--drop-count", str(drop_count)] if drop_layers is None else
                              ["--drop-layers", *map(str, drop_layers)])
                if drop_count == 0:
                    arguments.append("--train-eval")
                with self.subTest(drop_count=drop_count), redirect_stdout(io.StringIO()):
                    train_main(arguments)
                    restored = AutoModelForSequenceClassification.from_pretrained(final, local_files_only=True).eval()
                    self.assertEqual(len(restored.roberta.encoder.layer), 12 - drop_count)
                    self.assertEqual(restored.config.num_hidden_layers, 12 - drop_count)
                    self.assertEqual(restored.config.label2id, LABEL2ID)
                    if drop_layers is not None:
                        self.assertEqual(restored.config.layer_pruning["removed_original_layers_1based"], drop_layers)
                    with torch.inference_mode():
                        result = restored(**tokenizer("문장 일반", return_tensors="pt"), output_hidden_states=True)
                    self.assertEqual(tuple(result.logits.shape), (1, 3))
                    self.assertEqual(len(result.hidden_states), 13 - drop_count)
                    metadata = json.loads((final / "training_metadata.json").read_text(encoding="utf-8"))
                    self.assertEqual(metadata["completed_epochs"], 1)
                    self.assertEqual(metadata["drop_count"], drop_count)
                    self.assertEqual(metadata["drop_layers"], drop_layers)
                    self.assertEqual(metadata["train_eval"], drop_count == 0)
                    self.assertFalse(metadata["early_stopping"]["enabled"])
                    self.assertEqual(metadata["best_epoch"], 1)
                    self.assertEqual(metadata["data_split"]["split_seed"], 42)
                    self.assertEqual(len(metadata["timing"]["epochs"]), 1)
                    self.assertGreater(metadata["timing"]["train_call_wall_seconds"], 0)
                    report = (final / "training_report.md").read_text(encoding="utf-8")
                    self.assertIn("Precision (Macro)", report)
                    self.assertIn("Weighted F1", report)
                    self.assertIn("## Early stopping", report)
                    self.assertEqual(report.count("| Macro F1 |"), 1)
                    self.assertNotIn("| F1 (Macro) |", report)
                    self.assertNotIn("| 검증 수 |", report)
                    self.assertNotIn("True 클래스를 기준", report)
                    self.assertIn("| offensive |", report)
                    self.assertIn("학습 데이터 전체 재평가: " + ("켜짐" if drop_count == 0 else "꺼짐"), report)
                    states = list(checkpoints.glob("checkpoint-*/trainer_state.json"))
                    state = json.loads(states[-1].read_text(encoding="utf-8"))
                    self.assertEqual(any("train_macro_f1" in entry for entry in state["log_history"]), drop_count == 0)
                    self.assertTrue(any("eval_macro_f1" in entry for entry in state["log_history"]))
                    details = json.loads((final / "validation_details.json").read_text(encoding="utf-8"))
                    self.assertEqual(np.array(details["confusion_matrix"]).shape, (3, 3))
                    test_file = data / "heldout.tsv"
                    write_rows(test_file, rows)
                    evaluation = root / f"test_{drop_count}"
                    evaluate_main(["--model-dir", str(final), "--test-file", str(test_file),
                                   "--output-dir", str(evaluation)])
                    metrics = json.loads((evaluation / "test_metrics.json").read_text(encoding="utf-8"))
                    self.assertEqual(metrics["test_rows"], 3)
                    self.assertNotIn("test_f1", metrics)
                    self.assertFalse(any(key.startswith("test_support_") for key in metrics))
                    for key in ("test_macro_f1", "test_weighted_f1", "test_f1_none", "test_f1_offensive", "test_f1_hate"):
                        self.assertIn(key, metrics)
                    self.assertIn("binary_hate_vs_rest", metrics)
                    self.assertEqual(metrics["confusion_matrix_order"], list(LABEL2ID))
                    with (evaluation / "test_predictions.tsv").open(encoding="utf-8", newline="") as handle:
                        predictions = list(csv.DictReader(handle, delimiter="\t"))
                    self.assertEqual(len(predictions), 3)
                    for row in predictions:
                        self.assertAlmostEqual(sum(float(row[f"probability_{label}"]) for label in LABEL2ID), 1, places=6)
                    # Existing runs cannot be silently reused.
                    with self.assertRaises(SystemExit):
                        train_main(arguments)
            for path, content in untouched.items():
                self.assertEqual(path.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
