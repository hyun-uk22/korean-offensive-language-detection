from contextlib import redirect_stderr, redirect_stdout
import importlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, RobertaConfig,
                          RobertaForSequenceClassification, Trainer, TrainerControl,
                          TrainingArguments)

from early_stopping import MinEpochEarlyStoppingCallback, validate_early_stopping_arguments
from train import build_parser as binary_parser
from train_topdrop import build_parser as topdrop_parser
from train_3class import build_parser as threeclass_parser
from training_report import TrainingTimingCallback, best_checkpoint_epoch


class EarlyStoppingTests(unittest.TestCase):
    def simulate(self, scores, *, min_epochs=10, patience=5):
        callback = MinEpochEarlyStoppingCallback(min_epochs=min_epochs, patience=patience)
        args = SimpleNamespace(num_train_epochs=50)
        state, control = SimpleNamespace(epoch=0), TrainerControl()
        with redirect_stdout(io.StringIO()):
            callback.on_train_begin(args, state, control)
            for epoch, score in enumerate(scores, start=1):
                state.epoch = epoch
                # Train-set metrics and duplicate validation events must not affect patience.
                callback.on_evaluate(args, state, control, metrics={"train_macro_f1": 1.0})
                callback.on_evaluate(args, state, control, metrics={"eval_macro_f1": score})
                callback.on_evaluate(args, state, control, metrics={"eval_macro_f1": score})
                if control.should_training_stop:
                    break
            callback.on_train_end(args, state, control)
        return callback, state.epoch, control

    def test_best_epoch_2_stops_at_10_and_best_epoch_8_stops_at_13(self):
        for best, expected_stop in ((2, 10), (8, 13)):
            with self.subTest(best_epoch=best):
                scores = [0.4] * (best - 1) + [0.8] + [0.6] * 20
                callback, epoch, control = self.simulate(scores)
                self.assertTrue(control.should_training_stop)
                self.assertEqual(epoch, expected_stop)
                self.assertEqual(callback.best_epoch, best)
                self.assertEqual(callback.summary()["stop_reason"], "early_stopping")
                self.assertEqual(callback.summary()["epochs_without_improvement"], expected_stop - best)

    def test_ties_do_not_reset_patience_and_improvement_before_stop_does(self):
        callback, epoch, _ = self.simulate([0.8] * 30)
        self.assertEqual(epoch, 10)
        self.assertEqual(callback.best_epoch, 1)
        # A new best at epoch 10 must postpone the stop to epoch 15.
        callback, epoch, _ = self.simulate([0.4, 0.8] + [0.6] * 7 + [0.9] + [0.7] * 20)
        self.assertEqual(epoch, 15)
        self.assertEqual(callback.best_epoch, 10)

    def test_post_training_evaluation_cannot_change_the_saved_summary(self):
        callback, _, control = self.simulate([0.8] * 20)
        before = callback.summary()
        callback.on_evaluate(None, SimpleNamespace(epoch=11), control, metrics={"eval_macro_f1": 1.0})
        self.assertEqual(callback.summary(), before)

    def test_cli_defaults_and_minimum_epoch_validation(self):
        for parser_factory in (binary_parser, topdrop_parser, threeclass_parser):
            with self.subTest(parser=parser_factory.__module__):
                parser = parser_factory()
                args = parser.parse_args([])
                self.assertEqual((args.epochs, args.min_epochs, args.early_stopping_patience), (50, 10, 5))
                self.assertTrue(args.early_stopping)
                validate_early_stopping_arguments(parser, args)
                for flags in (["--epochs", "9"], ["--min-epochs", "0"], ["--early-stopping-patience", "0"]):
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        validate_early_stopping_arguments(parser, parser.parse_args(flags))
                disabled = parser.parse_args(["--epochs", "1", "--no-early-stopping"])
                validate_early_stopping_arguments(parser, disabled)
                self.assertFalse(disabled.early_stopping)

    def test_legacy_training_entry_points_also_expose_early_stopping_options(self):
        for name in ("train_drop_layer2", "train_drop_layer3_6", "train_drop_layer6", "train_drop_top_0"):
            with self.subTest(script=name):
                if not (Path(__file__).resolve().parents[1] / (name + ".py")).is_file():
                    self.skipTest("Optional legacy script is excluded from the repository")
                module = importlib.import_module(name)
                output = io.StringIO()
                with patch("sys.argv", [name + ".py", "--help"]), redirect_stdout(output):
                    with self.assertRaises(SystemExit) as raised:
                        module.main()
                self.assertEqual(raised.exception.code, 0)
                self.assertIn("--early-stopping-patience", output.getvalue())
                self.assertIn("--min-epochs", output.getvalue())


class EarlyStoppingTrainerTests(unittest.TestCase):
    def test_real_trainer_stops_saves_and_restores_best_weights_for_both_examples(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            dataset = Dataset.from_dict({"input_ids": [[0, 4, 2], [0, 5, 2]],
                                         "attention_mask": [[1, 1, 1], [1, 1, 1]], "labels": [0, 1]})
            with tempfile.TemporaryDirectory(prefix="early-stopping-trainer-") as temporary:
                for best_epoch, expected_stop in ((2, 10), (8, 13)):
                    with self.subTest(best_epoch=best_epoch), redirect_stdout(io.StringIO()):
                        scores = [0.4] * (best_epoch - 1) + [0.8] + [0.6] * 30
                        evaluations = []

                        def metrics(prediction):
                            evaluations.append(True)
                            return {"macro_f1": scores[len(evaluations) - 1]}

                        config = RobertaConfig(vocab_size=8, hidden_size=8, intermediate_size=16,
                                               num_attention_heads=2, num_hidden_layers=1,
                                               max_position_embeddings=16, num_labels=2)
                        model = RobertaForSequenceClassification(config)
                        callback, timer = MinEpochEarlyStoppingCallback(), TrainingTimingCallback()
                        trainer = Trainer(
                            model=model, args=TrainingArguments(
                                output_dir=str(Path(temporary) / str(best_epoch)), use_cpu=True,
                                num_train_epochs=50, per_device_train_batch_size=2, per_device_eval_batch_size=2,
                                eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
                                save_total_limit=2, load_best_model_at_end=True,
                                metric_for_best_model="macro_f1", greater_is_better=True,
                                report_to="none", disable_tqdm=True, dataloader_pin_memory=False,
                            ), train_dataset=dataset, eval_dataset=dataset, compute_metrics=metrics,
                            callbacks=[timer, callback],
                        )
                        trainer.train()
                        self.assertEqual(trainer.state.epoch, expected_stop)
                        self.assertEqual(len(evaluations), expected_stop)
                        self.assertEqual(best_checkpoint_epoch(trainer.state), best_epoch)
                        self.assertEqual(len(timer.epochs), expected_stop)
                        self.assertEqual(callback.stopped_epoch, expected_stop)
                        self.assertAlmostEqual(trainer.state.best_metric, 0.8)
                        restored = AutoModelForSequenceClassification.from_pretrained(
                            trainer.state.best_model_checkpoint, local_files_only=True)
                        for name, value in trainer.model.state_dict().items():
                            torch.testing.assert_close(value.cpu(), restored.state_dict()[name].cpu(), rtol=0, atol=0)
                        snapshot = callback.summary()
                        trainer.evaluate()
                        self.assertEqual(callback.summary(), snapshot)
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
