"""Fine-tune KLUE RoBERTa using train and validation only.

Usage: python train.py --epochs 50 --batch-size 32
Enable AEDA: python train.py --aeda
Dependencies: torch transformers datasets accelerate scikit-learn
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import time

from early_stopping import (MinEpochEarlyStoppingCallback, add_early_stopping_arguments,
                            validate_early_stopping_arguments)
from training_report import (TrainingTimingCallback, best_checkpoint_epoch,
                             format_duration, synchronize_device, write_training_report)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "korean-hate-speech" / "preprocessed"
DEFAULT_MODEL = ROOT / "models" / "roberta-hate"


def load_records(path):
    """Read only comment text and the preprocessed binary target."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"comments", "hate"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing comments/hate columns: {path}")
        records = []
        for line, row in enumerate(reader, start=2):
            label = (row.get("hate") or "").strip().lower()
            if label not in ("false", "true"):
                raise ValueError(f"Expected False/True at {path}:{line}")
            if not row.get("comments", "").strip():
                raise ValueError(f"Empty comment at {path}:{line}")
            records.append({"text": row["comments"], "labels": int(label == "true")})
    if not records:
        raise ValueError(f"Empty dataset: {path}")
    return records


def tokenize_records(records, tokenizer, max_length):
    from datasets import Dataset

    return Dataset.from_list(records).map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )


def compute_metrics(prediction):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    logits = prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    predicted = logits.argmax(axis=-1)
    labels = prediction.label_ids
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "macro_f1": float(f1_score(labels, predicted, labels=[0, 1],
                                   average="macro", zero_division=0)),
    }


def save_json(path, content):
    Path(path).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")


from transformers import TrainerCallback


class AedaEpochCallback(TrainerCallback):
    """Refresh the epoch seed before the training dataloader is consumed."""

    def __init__(self, dataset):
        self.dataset = dataset

    def on_epoch_begin(self, args, state, control, **kwargs):
        epoch = int(state.epoch or 0)
        self.dataset.set_epoch(epoch)
        print(f"\n[AEDA Epoch {epoch + 1}] Sampling fresh punctuation variants "
              f"(seed={self.dataset.seed}, epoch={epoch})")


class EpochMetricsCallback(TrainerCallback):
    """Log epoch-level train and validation metrics to W&B with 'epoch' as the X-axis."""

    def __init__(self, train_dataset, *, train_eval=True):
        self.train_dataset = train_dataset
        self.train_eval = train_eval
        self.trainer = None
        self._in_train_eval = False
        self._logged_epochs = set()

    def set_trainer(self, trainer):
        self.trainer = trainer

    def _evaluate_train_dataset(self):
        if not self.train_eval:
            return {}
        self._in_train_eval = True
        try:
            return self.trainer.evaluate(
                eval_dataset=self.train_dataset,
                metric_key_prefix="train",
            )
        finally:
            self._in_train_eval = False

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # 1. Prevent recursion during train evaluation and validate state
        if self._in_train_eval or self.trainer is None or metrics is None:
            return

        # 2. Only trigger on validation evaluations (contains eval_loss)
        if "eval_loss" not in metrics:
            return

        # 3. Calculate integer epoch regardless of batch_size
        current_epoch = int(round(state.epoch)) if state.epoch is not None else 1
        if current_epoch in self._logged_epochs:
            return

        # 4. Optionally evaluate the original Train dataset with recursion guard.
        train_metrics = self._evaluate_train_dataset()

        self._logged_epochs.add(current_epoch)

        # 5. Construct metrics with freshly evaluated validation and train results
        metrics_to_log = {
            "epoch": current_epoch,
            "train/loss": train_metrics.get("train_loss"),
            "train/accuracy": train_metrics.get("train_accuracy"),
            "train/precision": train_metrics.get("train_precision"),
            "train/recall": train_metrics.get("train_recall"),
            "train/f1": train_metrics.get("train_f1"),
            "train/macro_f1": train_metrics.get("train_macro_f1"),
            "eval/loss": metrics.get("eval_loss"),
            "eval/accuracy": metrics.get("eval_accuracy"),
            "eval/precision": metrics.get("eval_precision"),
            "eval/recall": metrics.get("eval_recall"),
            "eval/f1": metrics.get("eval_f1"),
            "eval/macro_f1": metrics.get("eval_macro_f1"),
        }
        metrics_to_log = {k: v for k, v in metrics_to_log.items() if v is not None}

        train_summary = (
            f"Train Loss: {metrics_to_log.get('train/loss', 0):.4f}, Macro F1: {metrics_to_log.get('train/macro_f1', 0):.4f} | "
            if self.train_eval else "Train evaluation: off | "
        )
        print(
            f"\n[Epoch {current_epoch}] {train_summary}"
            f"Val Loss: {metrics_to_log.get('eval/loss', 0):.4f}, Macro F1: {metrics_to_log.get('eval/macro_f1', 0):.4f}"
        )

        import wandb
        if wandb.run is not None:
            wandb.log(metrics_to_log)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-name", default="klue/roberta-base")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "roberta-hate")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=float, default=50, help="Maximum training epochs (default: 50)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--train-eval", action=argparse.BooleanOptionalAction, default=False,
                        help="Re-evaluate the full training set each epoch (default: off; --train-eval enables it)")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--aeda", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable AEDA resampled every training epoch (default: off)")
    parser.add_argument("--aeda-num-aug", type=int, default=1,
                        help="AEDA variant slots per original training row per epoch (default: 1)")
    parser.add_argument("--aeda-punctuation-ratio", type=float, default=0.3,
                        help="AEDA insertion bound: int(ratio * words + 1), capped at words (default: 0.3)")
    parser.add_argument("--wandb-project", default="hate-speech-detection", help="W&B project name")
    parser.add_argument("--wandb-run-name", default=None, help="W&B run name")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    add_early_stopping_arguments(parser)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_early_stopping_arguments(parser, args)
    if min(args.epochs, args.batch_size, args.eval_batch_size,
           args.learning_rate, args.max_length) <= 0:
        parser.error("Epochs, batch sizes, learning rate and max length must be positive")
    if args.aeda_num_aug < 1:
        parser.error("--aeda-num-aug must be a positive integer")
    if (not math.isfinite(args.aeda_punctuation_ratio)
            or not 0 < args.aeda_punctuation_ratio <= 1):
        parser.error("--aeda-punctuation-ratio must be in (0, 1]")

    # Validate local inputs before downloading a model.
    train = load_records(args.data_dir / "train.tsv")
    validation = load_records(args.data_dir / "validation.tsv")
    if {record["labels"] for record in train} != {0, 1}:
        raise ValueError("Train must contain both False and True labels")
    original_train = train
    augmented_train_rows = len(train) * args.aeda_num_aug if args.aeda else 0
    train_rows_per_epoch = len(train) + augmented_train_rows
    print(f"AEDA: {'on' if args.aeda else 'off'} | Original train: {len(original_train)}, "
          f"Variant slots per epoch: {augmented_train_rows}, "
          f"Total per epoch: {train_rows_per_epoch}")
    print(f"Full training-set evaluation each epoch: {'on' if args.train_eval else 'off'}", flush=True)

    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    if not args.no_wandb:
        import wandb
        os.environ["WANDB_PROJECT"] = args.wandb_project
        if wandb.run is None:
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config=vars(args),
            )
        # Define X-axis as 'epoch' so different batch sizes align at epoch 1, 2, 3...
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("eval/*", step_metric="epoch")

    # Seed before the randomly initialized classification head is created.
    set_seed(args.seed)
    print(f"Device: {'CUDA - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Train per epoch: {train_rows_per_epoch}, Validation: {len(validation)}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if args.max_length > tokenizer.model_max_length:
        raise ValueError("max-length exceeds the tokenizer context limit")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label={0: "False", 1: "True"},
        label2id={"False": 0, "True": 1},
    )
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",  # Managed cleanly via EpochMetricsCallback
        run_name=args.wandb_run_name,
        seed=args.seed,
        dataloader_num_workers=0,
    )
    # Keep train metrics comparable to the unaugmented baseline.
    train_metrics_dataset = tokenize_records(original_train, tokenizer, args.max_length)
    train_dataset = train_metrics_dataset
    if args.aeda:
        from training_data import AedaEpochDataset

        train_dataset = AedaEpochDataset(
            original_train, train_metrics_dataset, tokenizer, args.max_length,
            seed=args.seed, num_aug=args.aeda_num_aug,
            punctuation_ratio=args.aeda_punctuation_ratio,
            excluded_texts=(record["text"] for record in validation),
        )
    eval_dataset = tokenize_records(validation, tokenizer, args.max_length)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    if args.aeda:
        trainer.add_callback(AedaEpochCallback(train_dataset))
    epoch_callback = EpochMetricsCallback(train_metrics_dataset, train_eval=args.train_eval)
    epoch_callback.set_trainer(trainer)
    trainer.add_callback(epoch_callback)
    timing_callback = TrainingTimingCallback()
    trainer.add_callback(timing_callback)
    early_stopping = MinEpochEarlyStoppingCallback(
        min_epochs=args.min_epochs, patience=args.early_stopping_patience, enabled=args.early_stopping)
    trainer.add_callback(early_stopping)
    synchronize_device(training_args)
    training_started = time.perf_counter()
    train_result = trainer.train()
    synchronize_device(training_args)
    training_wall_seconds = time.perf_counter() - training_started
    timing = timing_callback.summary(training_wall_seconds,
                                     train_result.metrics.get("train_runtime"))
    selected_epoch = best_checkpoint_epoch(trainer.state)
    print(f"Total training time: {format_duration(training_wall_seconds)}")
    metrics = trainer.evaluate()
    if not args.no_wandb:
        import wandb
        wandb.finish()
    args.model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.model_dir))
    tokenizer.save_pretrained(str(args.model_dir))
    save_json(args.model_dir / "validation_metrics.json", metrics)
    metadata = {
        **{key: str(value) if isinstance(value, Path) else value
           for key, value in vars(args).items()},
        "label_mapping": {"False": 0, "True": 1},
        "aeda_mode": "per_epoch" if args.aeda else "off",
        "train_rows": train_rows_per_epoch,
        "original_train_rows": len(original_train),
        "augmented_train_rows": augmented_train_rows,
        "validation_rows": len(validation),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_epoch": selected_epoch,
        "best_metric": trainer.state.best_metric,
        "completed_epochs": trainer.state.epoch,
        "early_stopping": early_stopping.summary(),
        "timing": timing,
    }
    save_json(args.model_dir / "training_metadata.json", metadata)
    report_path = args.model_dir / "training_report.md"
    write_training_report(report_path, metadata=metadata,
                          validation_metrics=metrics, timing=timing)
    print(json.dumps(metrics, indent=2))
    print(f"Saved best model: {args.model_dir.resolve()}")
    print(f"Saved training report: {report_path.resolve()}")
    print("Run python test.py to evaluate the held-out test dataset.")


if __name__ == "__main__":
    main()
