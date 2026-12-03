from contextlib import redirect_stdout
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from train import EpochMetricsCallback, build_parser as binary_parser
from train_topdrop import build_parser as topdrop_parser
from train_3class import ThreeClassEpochMetricsCallback, build_parser as threeclass_parser


class TrainEvaluationTests(unittest.TestCase):
    def test_all_cli_entry_points_default_to_no_train_eval_and_accept_both_switches(self):
        for build_parser in (binary_parser, topdrop_parser, threeclass_parser):
            with self.subTest(parser=build_parser.__module__):
                self.assertFalse(build_parser().parse_args([]).train_eval)
                self.assertFalse(build_parser().parse_args(["--no-train-eval"]).train_eval)
                self.assertTrue(build_parser().parse_args(["--train-eval"]).train_eval)

    def test_switch_skips_only_train_evaluation_and_preserves_validation_logging(self):
        for callback_class in (EpochMetricsCallback, ThreeClassEpochMetricsCallback):
            for enabled in (True, False):
                with self.subTest(callback=callback_class.__name__, train_eval=enabled):
                    callback = callback_class(["original train data"], train_eval=enabled)
                    trainer = Mock()
                    callback.set_trainer(trainer)
                    state = SimpleNamespace(epoch=1)
                    validation = {"eval_loss": 0.2, "eval_macro_f1": 0.7, "eval_accuracy": 0.8}
                    train = {"train_loss": 0.1, "train_macro_f1": 0.9, "train_accuracy": 0.95}

                    def evaluate(**kwargs):
                        callback.on_evaluate(None, state, None, metrics=validation)
                        return train

                    trainer.evaluate.side_effect = evaluate
                    output = io.StringIO()
                    with patch("wandb.run", object()), patch("wandb.log") as log, redirect_stdout(output):
                        callback.on_evaluate(None, state, None, metrics={"train_loss": 0.1})
                        callback.on_evaluate(None, state, None, metrics=validation)
                        callback.on_evaluate(None, state, None, metrics=validation)
                        log.assert_called_once()
                        logged = log.call_args.args[0]
                    self.assertEqual(logged["epoch"], 1)
                    self.assertEqual(logged["eval/loss"], 0.2)
                    self.assertEqual(logged["eval/macro_f1"], 0.7)
                    if enabled:
                        trainer.evaluate.assert_called_once_with(
                            eval_dataset=callback.train_dataset, metric_key_prefix="train")
                        self.assertEqual(logged["train/macro_f1"], 0.9)
                        self.assertNotIn("Train evaluation: off", output.getvalue())
                    else:
                        trainer.evaluate.assert_not_called()
                        self.assertFalse(any(key.startswith("train/") for key in logged))
                        self.assertIn("Train evaluation: off", output.getvalue())
                    self.assertFalse(callback._in_train_eval)


if __name__ == "__main__":
    unittest.main()
