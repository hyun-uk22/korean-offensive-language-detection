"""Evaluate a fine-tuned classifier or a pretrained model on the test split.

Usage: python test.py
Pretrained baseline: python test.py --model-name klue/roberta-base
The pretrained baseline has an untrained classification head, not a zero-shot classifier.
This script does not train or select a model using test results.
"""

import argparse
import csv
import json
from pathlib import Path

from train import (DEFAULT_DATA, DEFAULT_MODEL, ROOT, compute_metrics,
                   load_records, save_json, tokenize_records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model-dir", type=Path,
                        help="Fine-tuned model directory (default: models/roberta-hate)")
    source.add_argument("--model-name",
                        help="Pretrained base model ID or path, e.g. klue/roberta-base")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_DATA / "test.tsv")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=None,
                        help="Pretrained mode only (default: 128); saved models use training metadata")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed set before initializing the pretrained model's classification head")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("batch-size must be positive")
    pretrained = args.model_name is not None
    args.output_dir = args.output_dir or ROOT / "outputs" / (
        "test_pretrained" if pretrained else "test"
    )
    if pretrained:
        max_length = args.max_length if args.max_length is not None else 128
        if max_length <= 0:
            parser.error("max-length must be positive")
        model_source = args.model_name
    else:
        if args.max_length is not None:
            parser.error("--max-length is only for --model-name; saved models use training metadata")
        args.model_dir = args.model_dir or DEFAULT_MODEL
        if not (args.model_dir / "config.json").is_file():
            parser.error(f"Saved model not found: {args.model_dir}. Run train.py or use --model-name klue/roberta-base.")
        metadata_file = args.model_dir / "training_metadata.json"
        if not metadata_file.is_file():
            parser.error("training_metadata.json is missing. Use a model saved by train.py.")
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        max_length = metadata["max_length"]
        model_source = str(args.model_dir.resolve())
    records = load_records(args.test_file)

    import numpy as np
    import torch
    from sklearn.metrics import classification_report, confusion_matrix
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=not pretrained)
    if max_length > tokenizer.model_max_length:
        raise ValueError("max-length exceeds the tokenizer context limit")
    if pretrained:
        print("Pretrained baseline: the binary classification head is untrained. "
              "These scores are not zero-shot hate-speech classification performance.")
        # Load only the pretrained backbone, ensuring that any existing task head
        # is discarded and this baseline always uses a fresh random binary head.
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(model_source)
        config = backbone.config
        config.num_labels = 2
        config.id2label = {0: "False", 1: "True"}
        config.label2id = {"False": 0, "True": 1}
        model = AutoModelForSequenceClassification.from_config(config)
        model.base_model.load_state_dict(backbone.state_dict(), strict=False)
        del backbone
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_source, local_files_only=True,
        )
    if model.config.num_labels != 2 or model.config.id2label != {0: "False", 1: "True"}:
        raise ValueError("Expected a binary model with 0=False and 1=True")
    dataset = tokenize_records(records, tokenizer, max_length)
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}; Test: {len(records)}")
    evaluator = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output_dir),
            per_device_eval_batch_size=args.batch_size,
            report_to="none",
            dataloader_num_workers=0,
            seed=args.seed,
        ),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    result = evaluator.predict(dataset, metric_key_prefix="test")
    logits = result.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    predicted = logits.argmax(axis=-1)
    # Stable softmax: probability of True, with argmax as the fixed decision rule.
    exp_logits = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probabilities = (exp_logits / exp_logits.sum(axis=-1, keepdims=True))[:, 1]
    report = classification_report(
        result.label_ids, predicted, labels=[0, 1], target_names=["False", "True"],
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(result.label_ids, predicted, labels=[0, 1]).tolist()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "test_metrics.json", {
        **result.metrics,
        "test_rows": len(records),
        "model_dir": None if pretrained else model_source,
        "model_source": model_source,
        "evaluation_mode": "pretrained_random_head" if pretrained else "fine_tuned",
        "classification_head_trained": not pretrained,
        "seed": args.seed,
        "max_length": max_length,
        "test_file": str(args.test_file.resolve()),
        "classification_report": report,
        "confusion_matrix": matrix,
        "confusion_matrix_order": ["False", "True"],
        "confusion_matrix_axes": "rows=true, columns=predicted",
    })
    with (args.output_dir / "test_predictions.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=[
            "comments", "true_label", "predicted_label", "probability_true",
        ])
        writer.writeheader()
        for row, prediction, probability in zip(records, predicted, probabilities):
            writer.writerow({
                "comments": row["text"],
                "true_label": bool(row["labels"]),
                "predicted_label": bool(prediction),
                "probability_true": float(probability),
            })
    print(json.dumps(result.metrics, indent=2))
    print(classification_report(result.label_ids, predicted, labels=[0, 1],
                                target_names=["False", "True"], zero_division=0))
    print(f"Confusion matrix (rows=true, columns=predicted; False, True): {matrix}")
    print(f"Saved evaluation: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
