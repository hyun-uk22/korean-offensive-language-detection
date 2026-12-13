"""Evaluate a saved three-class model on held-out data without training.

Usage: python test_3class.py --model-dir models/<threeclass_run>
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

from preprocessing.data_preprocessing_3class import ID2LABEL, LABEL2ID
from train import ROOT, save_json, tokenize_records
from train_3class import classification_details, compute_metrics, load_records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, help="Default: test.tsv beside the model's training data")
    parser.add_argument("--output-dir", type=Path, help="Default: outputs/test_3class_<model>_<timestamp>")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    metadata = json.loads((args.model_dir / "training_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("label_mapping") != LABEL2ID:
        parser.error("Expected a model trained by train_3class.py with none/offensive/hate labels")
    args.test_file = args.test_file or Path(metadata["data_dir"]) / "test.tsv"
    args.output_dir = args.output_dir or ROOT / "outputs" / (
        f"test_3class_{args.model_dir.name}_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    try:
        destination, source = args.output_dir.resolve(), args.model_dir.resolve()
        if destination == source or source in destination.parents or destination in source.parents:
            raise ValueError("Evaluation output must not overlap the saved model")
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise ValueError(f"Evaluation output must be new or empty: {destination}")
        records = load_records(args.test_file)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, local_files_only=True)
    if model.config.num_labels != 3 or model.config.id2label != ID2LABEL:
        parser.error("Expected a three-class model with 0=none, 1=offensive, 2=hate")
    dataset = tokenize_records(records, tokenizer, metadata["max_length"])
    evaluator = Trainer(
        model=model, args=TrainingArguments(
            output_dir=str(args.output_dir), per_device_eval_batch_size=args.batch_size,
            report_to="none", dataloader_num_workers=0, seed=args.seed,
        ),
        processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    result = evaluator.predict(dataset, metric_key_prefix="test")
    logits = result.predictions[0] if isinstance(result.predictions, tuple) else result.predictions
    exp_logits = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probabilities = exp_logits / exp_logits.sum(axis=-1, keepdims=True)
    predicted = logits.argmax(axis=-1)
    # Collapse probabilities, not the three-class argmax: same two-way argmax rule as test.py.
    binary_probabilities = np.column_stack((probabilities[:, :2].sum(axis=1), probabilities[:, 2]))
    binary_predicted = binary_probabilities.argmax(axis=-1)
    binary_labels = (result.label_ids == LABEL2ID["hate"]).astype(int)
    binary_metrics = {
        "decision_rule": "argmax([P(none)+P(offensive), P(hate)]); ties select False",
        "accuracy": float(accuracy_score(binary_labels, binary_predicted)),
        "macro_f1": float(f1_score(binary_labels, binary_predicted, labels=[0, 1], average="macro", zero_division=0)),
        "precision": float(precision_score(binary_labels, binary_predicted, zero_division=0)),
        "recall": float(recall_score(binary_labels, binary_predicted, zero_division=0)),
        "f1": float(f1_score(binary_labels, binary_predicted, zero_division=0)),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "test_metrics.json", {
        **result.metrics, **classification_details(result.label_ids, predicted),
        "binary_hate_vs_rest": binary_metrics,
        "test_rows": len(records), "model_dir": str(args.model_dir.resolve()),
        "test_file": str(args.test_file.resolve()), "max_length": metadata["max_length"],
    })
    with (args.output_dir / "test_predictions.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=[
            "comments", "true_label", "predicted_label", "probability_none", "probability_offensive",
            "probability_hate", "binary_true_label", "binary_predicted_label",
        ])
        writer.writeheader()
        for index, record in enumerate(records):
            writer.writerow({
                "comments": record["text"], "true_label": ID2LABEL[record["labels"]],
                "predicted_label": ID2LABEL[int(predicted[index])],
                **{f"probability_{label}": float(probabilities[index, label_id])
                   for label, label_id in LABEL2ID.items()},
                "binary_true_label": bool(binary_labels[index]),
                "binary_predicted_label": bool(binary_predicted[index]),
            })
    print(json.dumps(result.metrics, indent=2))
    print(f"Binary hate-vs-rest metrics: {binary_metrics}")
    print(f"Saved evaluation: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
