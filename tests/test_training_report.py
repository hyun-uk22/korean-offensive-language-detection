from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from training_report import (TrainingTimingCallback, best_checkpoint_epoch,
                             format_duration, write_training_report)


class TrainingReportTests(unittest.TestCase):
    def test_epoch_timing_separates_training_and_evaluation_save(self):
        times = iter([10, 16, 21, 25, 29, 34])
        callback = TrainingTimingCallback(clock=lambda: next(times), synchronize=lambda args: None)
        state = SimpleNamespace(epoch=0)
        callback.on_epoch_begin(None, state, None)
        state.epoch = 1
        callback.on_epoch_end(None, state, None)
        callback.on_save(None, state, None)
        callback.on_save(None, state, None)  # no duplicate epoch entry
        callback.on_epoch_begin(None, state, None)
        state.epoch = 2
        callback.on_epoch_end(None, state, None)
        callback.on_save(None, state, None)
        callback.on_train_end(None, state, None)
        self.assertEqual(callback.epochs, [
            {"epoch": 1, "training_seconds": 6, "evaluation_and_save_seconds": 5, "total_seconds": 11},
            {"epoch": 2, "training_seconds": 4, "evaluation_and_save_seconds": 5, "total_seconds": 9},
        ])
        summary = callback.summary(30, 29)
        self.assertEqual(summary["training_seconds"], 10)
        self.assertEqual(summary["epoch_total_seconds"], 20)
        self.assertEqual(summary["train_call_wall_seconds"], 30)

    def test_partial_epoch_is_finalized_without_a_save_event(self):
        times = iter([10, 13, 17])
        callback = TrainingTimingCallback(clock=lambda: next(times), synchronize=lambda args: None)
        state = SimpleNamespace(epoch=0)
        callback.on_epoch_begin(None, state, None)
        state.epoch = 0.5
        callback.on_epoch_end(None, state, None)
        callback.on_train_end(None, state, None)
        self.assertEqual(callback.epochs[0]["epoch"], 0.5)
        self.assertEqual(callback.epochs[0]["training_seconds"], 3)
        self.assertEqual(callback.epochs[0]["total_seconds"], 7)

    def test_best_checkpoint_epoch_is_not_last_epoch(self):
        state = SimpleNamespace(best_model_checkpoint="outputs/checkpoint-10", best_global_step=10,
                                epoch=2, log_history=[
                                    {"step": 10, "epoch": 1, "eval_macro_f1": 0.9},
                                    {"step": 20, "epoch": 2, "eval_macro_f1": 0.4},
                                    {"step": 20, "epoch": 2, "eval_macro_f1": 0.9},
                                ])
        self.assertEqual(best_checkpoint_epoch(state), 1)
        del state.best_global_step
        self.assertEqual(best_checkpoint_epoch(state), 1)

    def test_report_contains_best_metrics_final_epoch_and_all_epoch_times(self):
        metadata = dict(best_epoch=1, model_name="tiny-model", best_checkpoint="checkpoint-10",
                        best_metric=0.9, epochs=2, completed_epochs=2, original_train_rows=4,
                        train_rows=8, validation_rows=2, aeda_mode="per_epoch", seed=42)
        metrics = {"eval_loss": 0.123456, "eval_accuracy": 0.8, "eval_precision": 0.7,
                   "eval_recall": 0.6, "eval_f1": 0.65, "eval_macro_f1": 0.9, "epoch": 2}
        timing = dict(train_call_wall_seconds=30, training_seconds=10, epoch_total_seconds=20,
                      trainer_runtime_seconds=29, epochs=[
                          dict(epoch=1, training_seconds=6, evaluation_and_save_seconds=5, total_seconds=11),
                          dict(epoch=2, training_seconds=4, evaluation_and_save_seconds=5, total_seconds=9),
                      ])
        with tempfile.TemporaryDirectory(prefix="training-report-test-") as directory:
            path = Path(directory) / "training_report.md"
            write_training_report(path, metadata=metadata, validation_metrics=metrics, timing=timing)
            report = path.read_text(encoding="utf-8")
        self.assertIn("최고 체크포인트 epoch: 1", report)
        self.assertIn("실제 마지막 epoch: 2", report)
        self.assertIn("| Macro F1 | 0.900000 |", report)
        self.assertIn("| 1 | 6.000 | 5.000 | 11.000 |", report)
        self.assertIn("| 2 | 4.000 | 5.000 | 9.000 |", report)
        self.assertIn("30.000초", report)
        self.assertIn("테스트 데이터는 사용하지 않았습니다", report)

    def test_duration_format_handles_hour_and_minute_boundaries(self):
        self.assertEqual(format_duration(3661.125), "3661.125초 (01:01:01.125)")
        self.assertEqual(format_duration(59.9999), "60.000초 (00:01:00.000)")
        self.assertEqual(format_duration(None), "확인 불가")


if __name__ == "__main__":
    unittest.main()
