"""Validation Macro F1 early stopping with a minimum training epoch count."""

import argparse
import math

from transformers import TrainerCallback


def add_early_stopping_arguments(parser):
    parser.add_argument("--early-stopping", action=argparse.BooleanOptionalAction, default=True,
                        help="Stop after validation Macro F1 plateaus (default: on)")
    parser.add_argument("--min-epochs", type=int, default=10,
                        help="Minimum epochs before early stopping may trigger (default: 10)")
    parser.add_argument("--early-stopping-patience", type=int, default=5,
                        help="Epochs without a strictly higher validation Macro F1 (default: 5)")


def validate_early_stopping_arguments(parser, args):
    if args.min_epochs < 1 or args.early_stopping_patience < 1:
        parser.error("--min-epochs and --early-stopping-patience must be positive integers")
    if args.early_stopping and args.epochs < args.min_epochs:
        parser.error("--epochs is the maximum and must be >= --min-epochs when early stopping is enabled; "
                     "use --no-early-stopping for shorter smoke runs")


class MinEpochEarlyStoppingCallback(TrainerCallback):
    """Stop at max(min_epochs, best_epoch + patience) absent further improvement.

    Observe only validation evaluations, including epochs before min_epochs.
    Ties do not reset patience. Post-training evaluation cannot change the result.
    """

    def __init__(self, *, min_epochs=10, patience=5, enabled=True):
        for name, value in (("min_epochs", min_epochs), ("patience", patience)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.min_epochs = min_epochs
        self.patience = patience
        self.enabled = enabled
        self.best_metric = None
        self.best_epoch = None
        self.last_epoch = None
        self.stopped_epoch = None
        self.max_epochs = None
        self._training_active = False

    def on_train_begin(self, args, state, control, **kwargs):
        self.best_metric = self.best_epoch = self.last_epoch = self.stopped_epoch = None
        self.max_epochs = float(args.num_train_epochs)
        self._training_active = True
        print(f"Early stopping: {'on' if self.enabled else 'off'} | "
              f"validation Macro F1 | minimum {self.min_epochs} epochs | patience {self.patience}")

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not self.enabled or not self._training_active or metrics is None or "eval_macro_f1" not in metrics:
            return
        epoch = float(state.epoch)
        if self.last_epoch is not None and epoch <= self.last_epoch:
            return
        score = float(metrics["eval_macro_f1"])
        if not math.isfinite(score):
            raise ValueError("Early stopping requires a finite validation Macro F1")
        self.last_epoch = epoch
        if self.best_metric is None or score > self.best_metric:
            self.best_metric, self.best_epoch = score, epoch
        epochs_without_improvement = epoch - self.best_epoch
        if epoch + 1e-8 >= self.min_epochs and epochs_without_improvement + 1e-8 >= self.patience:
            control.should_training_stop = True
            self.stopped_epoch = epoch
            print(f"Early stopping at epoch {epoch:g}: best validation Macro F1 "
                  f"{self.best_metric:.6f} at epoch {self.best_epoch:g}; "
                  f"no improvement for {epochs_without_improvement:g} epochs")

    def on_train_end(self, args, state, control, **kwargs):
        self._training_active = False

    def summary(self):
        stopped_early = (self.stopped_epoch is not None and self.max_epochs is not None
                         and self.stopped_epoch < self.max_epochs)
        return {
            "enabled": self.enabled, "monitor": "eval_macro_f1", "mode": "max",
            "min_epochs": self.min_epochs, "patience": self.patience,
            "improvement_rule": "strictly_greater; ties_do_not_reset_patience",
            "best_metric": self.best_metric, "best_epoch": self.best_epoch,
            "epochs_without_improvement": (self.last_epoch - self.best_epoch
                                           if self.best_epoch is not None else None),
            "stopped_epoch": self.stopped_epoch, "stopped_early": stopped_early,
            "stop_reason": "early_stopping" if stopped_early else "max_epochs",
        }
