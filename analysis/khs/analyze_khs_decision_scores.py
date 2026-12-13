"""Compare score rankings and validation errors of saved KHS binary models."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from transformers import AutoModelForSequenceClassification, AutoTokenizer


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL_ARTIFACTS = ROOT / "presentation"
TARGET = 0.70


def read_validation(folder):
    path = ROOT / "korean-hate-speech" / folder / "validation.tsv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def predict(path, texts, device, max_length):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    model.to(device).eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(texts), 16):
            batch = tokenizer(texts[start:start + 16], padding=True, truncation=True,
                              max_length=max_length, return_tensors="pt").to(device)
            scores.extend(model(**batch).logits.softmax(dim=-1)[:, 1].cpu().tolist())
    return np.array(scores)


def summarize(scores, truth, labels):
    precision, recall, thresholds = precision_recall_curve(truth, scores)
    eligible = np.flatnonzero(recall[:-1] >= TARGET)
    best = max(eligible, key=lambda i: (precision[i], recall[i], thresholds[i]))
    default = scores > 0.5
    return {
        "ap": float(average_precision_score(truth, scores)),
        "threshold": float(thresholds[best]),
        "matched_p": float(precision[best]),
        "matched_r": float(recall[best]),
        "macro_f1": float(f1_score(truth, default, average="macro")),
        "none_fp": int((default & (labels == "none")).sum()),
        "offensive_fp": int((default & (labels == "offensive")).sum()),
        "hate_fn": int((~default & truth).sum()),
    }


def main():
    binary = read_validation("preprocessed")
    original = read_validation("preprocessed_3class")
    texts = [row["comments"] for row in binary]
    labels = np.array([row["hate"] for row in original])
    truth = labels == "hate"
    if texts != [row["comments"] for row in original] or list(truth) != [
        row["hate"] == "True" for row in binary
    ]:
        raise ValueError("Validation rows or labels are not aligned.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = []
    score_columns = {}
    for condition in ("base", "undersampled"):
        for depth in (1, 12):
            for seed in (42, 43, 44):
                name = f"{condition}_L{depth}_seed{seed}"
                path = (
                    ROOT / "runs" / "multiseed" / f"khs_init_pretrained_L{depth}_seed{seed}"
                    if condition == "base"
                    else LOCAL_ARTIFACTS / "khs_label_experiments" / "models" / name
                )
                print(f"{device}: {name}", flush=True)
                metadata = json.loads((path / "training_metadata.json").read_text(encoding="utf-8"))
                scores = predict(path, texts, device, metadata["max_length"])
                result = summarize(scores, truth, labels)
                saved = json.loads((path / "validation_metrics.json").read_text(encoding="utf-8"))
                if not np.isclose(result["macro_f1"], saved["eval_macro_f1"], atol=1e-10, rtol=0):
                    raise ValueError(f"Default prediction disagrees with saved metrics: {name}")
                results.append({"condition": condition, "depth": depth, "seed": seed, **result})
                score_columns[name] = scores

    with (LOCAL_ARTIFACTS / "KHS_검증_문장별_판정점수.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["validation_row", "original_label", *score_columns])
        for index, label in enumerate(labels):
            writer.writerow([index + 1, label, *(float(scores[index]) for scores in score_columns.values())])
    print(json.dumps(results))


if __name__ == "__main__":
    main()
