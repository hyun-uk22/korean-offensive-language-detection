"""Train K-HATERS normal/offensive/L1_hate/L2_hate with 12 to 1 Encoders.

Prepare once: python -m preprocessing.data_preprocessing_khaters
Train 12 layers: python train_4class.py --drop-count 0 --epochs 50
Train 1 layer: python train_4class.py --drop-count 11 --epochs 50
Selected layers: python train_4class.py --drop-layers 3 6 --epochs 50
Training defaults match train_3class.py; source TSVs are never modified.
"""

from collections import Counter
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time

from early_stopping import MinEpochEarlyStoppingCallback, validate_early_stopping_arguments
from train import AedaEpochCallback, EpochMetricsCallback, ROOT, save_json, tokenize_records
from train_topdrop import (build_parser as build_topdrop_parser, prune_layers,
                           resolve_layer_selection, validate_output_paths)
from training_report import (TrainingTimingCallback, best_checkpoint_epoch,
                             format_duration, synchronize_device, write_training_report)


DEFAULT_DATA = ROOT / "data" / "khaters" / "fourclass"
LABEL2ID = {"normal": 0, "offensive": 1, "L1_hate": 2, "L2_hate": 3}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}


def load_records(path, *, excluded_rows=None):
    """Keep four original labels; skip empty texts without changing source files.

    The original K-HATERS train split contains one empty offensive comment.
    Match the existing binary/three-class training data's exclusion of that row.
    """
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"comments", "hate"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing comments/hate columns: {path}")
        records = []
        for line, row in enumerate(reader, start=2):
            label = row.get("hate")
            if label not in LABEL2ID:
                raise ValueError(f"Expected normal/offensive/L1_hate/L2_hate at {path}:{line}; "
                                 "use data/khaters/fourclass")
            if not (row.get("comments") or "").strip():
                if excluded_rows is not None:
                    excluded_rows.append({"tsv_line": line, "original_label": label,
                                          "reason": "empty_text"})
                continue
            records.append({"text": row["comments"], "labels": LABEL2ID[label]})
    if not records:
        raise ValueError(f"Empty dataset after excluding blank comments: {path}")
    return records


def compute_metrics(prediction):
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

    logits = prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    if logits.ndim != 2 or logits.shape[1] != 4:
        raise ValueError("Expected four logits per example")
    labels, predicted = prediction.label_ids, logits.argmax(axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, labels=list(ID2LABEL), zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_precision": float(np.mean(precision)), "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(f1_score(labels, predicted, labels=list(ID2LABEL),
                                      average="weighted", zero_division=0)),
    }
    for index, label in ID2LABEL.items():
        metrics.update({f"precision_{label}": float(precision[index]),
                        f"recall_{label}": float(recall[index]),
                        f"f1_{label}": float(f1[index])})
    return metrics


class FourClassEpochMetricsCallback(EpochMetricsCallback):
    """Log explicit averages and each class to both the terminal and W&B."""

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if self._in_train_eval or self.trainer is None or metrics is None or "eval_loss" not in metrics:
            return
        epoch = int(round(state.epoch)) if state.epoch is not None else 1
        if epoch in self._logged_epochs:
            return
        train_metrics = self._evaluate_train_dataset()
        self._logged_epochs.add(epoch)
        metric_names = ["loss", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
        metric_names += [f"{metric}_{label}" for label in LABEL2ID
                         for metric in ("precision", "recall", "f1")]
        metrics_to_log = {"epoch": epoch}
        for prefix, values in (("train", train_metrics), ("eval", metrics)):
            for name in metric_names:
                key = f"{prefix}_{name}"
                if key in values:
                    metrics_to_log[f"{prefix}/{name}"] = values[key]
        print(f"\n[Epoch {epoch}]")
        for prefix, title in (("train", "Train"), ("eval", "Eval")):
            if prefix == "train" and not self.train_eval:
                print("Train evaluation: off")
                continue
            values = [f"{name}={metrics_to_log[f'{prefix}/{name}']:.4f}"
                      for name in ("loss", "macro_f1", "weighted_f1",
                                   *(f"f1_{label}" for label in LABEL2ID))
                      if f"{prefix}/{name}" in metrics_to_log]
            print(f"{title}: " + " | ".join(values))
        import wandb
        if wandb.run is not None:
            wandb.log(metrics_to_log)


def classification_details(labels, predicted):
    from sklearn.metrics import classification_report, confusion_matrix

    return {
        "classification_report": classification_report(
            labels, predicted, labels=list(ID2LABEL), target_names=list(LABEL2ID),
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=list(ID2LABEL)).tolist(),
        "confusion_matrix_order": list(LABEL2ID),
        "confusion_matrix_axes": "rows=true, columns=predicted",
    }


def build_parser():
    parser = build_topdrop_parser(initialization_options=False)
    parser.description = __doc__
    parser.set_defaults(data_dir=DEFAULT_DATA)
    for action in parser._actions:
        if action.dest == "data_dir":
            action.help = "Four-class TSV folder (default: data/khaters/fourclass)"
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_early_stopping_arguments(parser, args)
    try:
        selection = resolve_layer_selection(args.drop_count, args.drop_layers)
    except ValueError as error:
        parser.error(str(error))
    args.drop_count = selection["drop_count"]
    if args.drop_layers is not None:
        args.drop_layers = selection["removed_layers"]
    run_name = "fourclass_" + selection["run_tag"] + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    args.output_dir = args.output_dir or ROOT / "outputs" / run_name
    args.model_dir = args.model_dir or ROOT / "models" / run_name
    args.wandb_run_name = args.wandb_run_name or run_name
    args.drop_strategy = selection["strategy"]
    for name in ("epochs", "batch_size", "eval_batch_size", "learning_rate", "max_length"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{name.replace('_', '-')} must be positive and finite")
    if args.aeda_num_aug < 1:
        parser.error("--aeda-num-aug must be positive")
    if not math.isfinite(args.aeda_punctuation_ratio) or not 0 < args.aeda_punctuation_ratio <= 1:
        parser.error("--aeda-punctuation-ratio must be in (0, 1]")
    source = Path(args.model_name)
    source_dir = source if source.is_dir() else None
    excluded_rows = {"train": [], "validation": []}
    try:
        validate_output_paths(args.model_dir, args.output_dir, source_dir)
        train = load_records(args.data_dir / "train.tsv", excluded_rows=excluded_rows["train"])
        validation = load_records(args.data_dir / "validation.tsv", excluded_rows=excluded_rows["validation"])
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if {row["labels"] for row in train} != set(ID2LABEL):
        parser.error("Train must contain all four classes: normal/offensive/L1_hate/L2_hate")
    split_metadata_path = args.data_dir / "split_metadata.json"
    split_metadata = (json.loads(split_metadata_path.read_text(encoding="utf-8"))
                      if split_metadata_path.is_file() else None)
    print(f"Four-class classification: {LABEL2ID}", flush=True)
    print(f"Source: {args.model_name} | Strategy: {args.drop_strategy} | "
          f"Remove original layers {selection['removed_layers']} | 12 -> {12 - args.drop_count}", flush=True)
    print(f"Final model: {args.model_dir.resolve()}\nCheckpoints: {args.output_dir.resolve()}", flush=True)
    print(f"Full training-set evaluation each epoch: {'on' if args.train_eval else 'off'}", flush=True)
    print(f"Train: {len(train)} {dict(Counter(ID2LABEL[row['labels']] for row in train))}", flush=True)
    print(f"Excluded empty comments: train={len(excluded_rows['train'])}, "
          f"validation={len(excluded_rows['validation'])}; source TSVs unchanged", flush=True)

    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=source_dir is not None)
    if args.max_length > tokenizer.model_max_length:
        parser.error("--max-length exceeds the tokenizer context limit")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, local_files_only=source_dir is not None,
        num_labels=4, id2label=ID2LABEL, label2id=LABEL2ID,
    )
    try:
        pruning = prune_layers(model, selection["removed_layers"], strategy=args.drop_strategy)
    except ValueError as error:
        parser.error(str(error))
    print(f"Retained original layers: {pruning['retained_original_layers_1based']}", flush=True)
    print(f"Parameters: {pruning['parameters_before']:,} -> {pruning['parameters_after']:,}", flush=True)
    print(f"Device: {'CUDA - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
    if not args.no_wandb:
        import wandb
        os.environ["WANDB_PROJECT"] = args.wandb_project
        if wandb.run is None:
            wandb.init(project=args.wandb_project, name=args.wandb_run_name,
                       config={**vars(args), "task": "four_class", "label_mapping": LABEL2ID,
                               "metric_average": "macro", "layer_pruning": pruning})
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("eval/*", step_metric="epoch")

    original_dataset = tokenize_records(train, tokenizer, args.max_length)
    train_dataset = original_dataset
    if args.aeda:
        from training_data import AedaEpochDataset
        train_dataset = AedaEpochDataset(
            train, original_dataset, tokenizer, args.max_length, seed=args.seed,
            num_aug=args.aeda_num_aug, punctuation_ratio=args.aeda_punctuation_ratio,
            excluded_texts=(row["text"] for row in validation),
        )
    eval_dataset = tokenize_records(validation, tokenizer, args.max_length)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir), learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="macro_f1", greater_is_better=True,
        report_to="none", run_name=args.wandb_run_name, seed=args.seed, dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_dataset, eval_dataset=eval_dataset,
        processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    if args.aeda:
        trainer.add_callback(AedaEpochCallback(train_dataset))
    epoch_metrics = FourClassEpochMetricsCallback(original_dataset, train_eval=args.train_eval)
    epoch_metrics.set_trainer(trainer)
    trainer.add_callback(epoch_metrics)
    timing_callback = TrainingTimingCallback()
    trainer.add_callback(timing_callback)
    early_stopping = MinEpochEarlyStoppingCallback(
        min_epochs=args.min_epochs, patience=args.early_stopping_patience, enabled=args.early_stopping)
    trainer.add_callback(early_stopping)
    synchronize_device(training_args)
    started = time.perf_counter()
    train_result = trainer.train()
    synchronize_device(training_args)
    total_seconds = time.perf_counter() - started
    timing = timing_callback.summary(total_seconds, train_result.metrics.get("train_runtime"))
    selected_epoch = best_checkpoint_epoch(trainer.state)
    print(f"Total training time: {format_duration(total_seconds)}")
    # Evaluate restored best weights on validation only; never open test.tsv here.
    result = trainer.predict(eval_dataset, metric_key_prefix="eval")
    metrics = result.metrics
    logits = result.predictions[0] if isinstance(result.predictions, tuple) else result.predictions
    details = classification_details(result.label_ids, logits.argmax(axis=-1))
    if not args.no_wandb:
        import wandb
        wandb.finish()
    args.model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.model_dir))
    tokenizer.save_pretrained(str(args.model_dir))
    metadata = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "task": "four_class", "num_labels": 4, "metric_average": "macro",
        "initialization": "local_saved_model" if source_dir is not None else "pretrained_model",
        "label_mapping": LABEL2ID, "data_split": split_metadata,
        "excluded_rows": excluded_rows,
        "source_train_rows": len(train) + len(excluded_rows["train"]),
        "source_validation_rows": len(validation) + len(excluded_rows["validation"]),
        "layer_pruning": pruning, "num_hidden_layers": pruning["num_hidden_layers"],
        "aeda_mode": "per_epoch" if args.aeda else "off",
        "train_rows": len(train_dataset), "original_train_rows": len(train),
        "augmented_train_rows": len(train_dataset) - len(train), "validation_rows": len(validation),
        "best_checkpoint": trainer.state.best_model_checkpoint, "best_epoch": selected_epoch,
        "best_metric": trainer.state.best_metric, "completed_epochs": trainer.state.epoch, "timing": timing,
        "early_stopping": early_stopping.summary(),
    }
    save_json(args.model_dir / "validation_metrics.json", metrics)
    save_json(args.model_dir / "validation_details.json", details)
    save_json(args.model_dir / "training_metadata.json", metadata)
    report_path = args.model_dir / "training_report.md"
    write_training_report(report_path, metadata=metadata, validation_metrics=metrics, timing=timing)
    with report_path.open("a", encoding="utf-8") as handle:
        handle.write("\n## 4분류 및 Encoder 설정\n\n"
                     f"- 라벨: `{LABEL2ID}`\n"
                     f"- 남긴 원래 층 번호: {pruning['retained_original_layers_1based']}\n"
                     f"- 제거 전략: {pruning['strategy']}\n"
                     f"- 제거한 원래 층 번호: {pruning['removed_original_layers_1based']}\n"
                     f"- 파라미터 수: {pruning['parameters_before']:,} → {pruning['parameters_after']:,}\n"
                     f"- 빈 댓글 제외: 학습 {len(excluded_rows['train'])}개, 검증 {len(excluded_rows['validation'])}개; "
                     "원본 TSV는 변경하지 않음\n"
                     "- 이진·3분류 Macro F1과 4분류 Macro F1은 서로 다른 과제의 지표입니다.\n\n"
                     "| 클래스 | Precision | Recall | F1 |\n|---|---:|---:|---:|\n")
        for label in LABEL2ID:
            handle.write(f"| {label} | {metrics[f'eval_precision_{label}']:.6f} | "
                         f"{metrics[f'eval_recall_{label}']:.6f} | {metrics[f'eval_f1_{label}']:.6f} |\n")
        handle.write("\n혼동행렬: 행=정답, 열=예측; 순서=" + ", ".join(LABEL2ID) + "\n\n"
                     "| 정답 / 예측 | " + " | ".join(LABEL2ID) + " |\n|---|---:|---:|---:|---:|\n")
        for label, row in zip(LABEL2ID, details["confusion_matrix"]):
            handle.write(f"| {label} | " + " | ".join(map(str, row)) + " |\n")
    print(json.dumps(metrics, indent=2))
    print(f"Saved best {pruning['num_hidden_layers']}-layer four-class model: {args.model_dir.resolve()}")
    print(f"Saved training report: {report_path.resolve()}")


if __name__ == "__main__":
    main()
