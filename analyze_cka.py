"""Compare saved classifiers using within-model, layer-wise linear CKA.

Example: python analyze_cka.py --models base base_augmentation batch_16 epochs_25
No training, pruning, or writes to model directories are performed.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def linear_cka(features, *, debiased=False, variance_tolerance=1e-10):
    """Return layer-by-layer CKA and centered/raw feature energy ratios.

    features: [layers, examples, dimensions]. Use float64 for centering and
    HSIC. The debiased variant uses U-centered Gram matrices (unbiased HSIC);
    its normalized CKA ratio can still be biased and can be negative.
    Near-constant layers are undefined (NaN), rather than assigned high CKA.
    """
    x = torch.as_tensor(features, dtype=torch.float64, device="cpu")
    if x.ndim != 3 or x.shape[1] < (4 if debiased else 2):
        raise ValueError("Expected [layers, examples, dimensions] with enough examples")
    if not torch.isfinite(x).all():
        raise ValueError("Representations contain non-finite values")
    raw_energy = x.square().sum(dim=(1, 2))
    x = x - x.mean(dim=1, keepdim=True)
    centered_energy = x.square().sum(dim=(1, 2))
    ratios = centered_energy / raw_energy.clamp_min(torch.finfo(x.dtype).tiny)
    grams = x @ x.transpose(1, 2)
    if debiased:
        n = x.shape[1]
        grams.diagonal(dim1=1, dim2=2).zero_()
        row_sums = grams.sum(dim=2, keepdim=True)
        total = grams.sum(dim=(1, 2), keepdim=True)
        grams = (grams - row_sums / (n - 2) - row_sums.transpose(1, 2) / (n - 2)
                 + total / ((n - 1) * (n - 2)))
        grams.diagonal(dim1=1, dim2=2).zero_()
    else:
        row_means = grams.mean(dim=2, keepdim=True)
        grams = (grams - row_means - row_means.transpose(1, 2)
                 + grams.mean(dim=(1, 2), keepdim=True))
    flat = grams.flatten(1)
    norms = torch.linalg.vector_norm(flat, dim=1)
    valid = (ratios > variance_tolerance) & (norms > 0)
    normalized = flat / norms.clamp_min(torch.finfo(x.dtype).tiny)[:, None]
    matrix = (normalized @ normalized.T).clamp(-1, 1)
    matrix[~valid, :] = float("nan")
    matrix[:, ~valid] = float("nan")
    return matrix.numpy(), ratios.numpy()


def rank_candidates(matrices):
    """Rank removal of layer k by similarity of H[k] to predecessor H[k-1].

    Conservative score = minimum of global, False-only, True-only debiased
    CKA. This is a screening heuristic, not an estimate of post-pruning F1.
    Layer 1 is unranked: its CLS predecessor is the constant embedding vector.
    """
    candidates = []
    for index in range(1, matrices["all"].shape[0]):
        scores = {group: float(matrix[index - 1, index]) for group, matrix in matrices.items()}
        if not all(math.isfinite(value) for value in scores.values()):
            continue
        candidates.append({"remove_layer": index + 1, "predecessor_layer": index,
                           "score": min(scores.values()), "cka": scores})
    return sorted(candidates, key=lambda row: (-row["score"], row["remove_layer"]))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_model(path):
    return {p.name: file_hash(p) for p in sorted(path.iterdir()) if p.is_file()}


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_matrix(path, matrix):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["layer"] + list(range(1, len(matrix) + 1)))
        for index, row in enumerate(matrix, 1):
            writer.writerow([index] + [f"{v:.10f}" if np.isfinite(v) else "" for v in row])


def collect_features(model_path, records, device, batch_size, max_length):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
    model.to(device).eval()
    if max_length > tokenizer.model_max_length:
        raise ValueError(f"max_length exceeds tokenizer limit: {model_path}")
    chunks = []
    logits_parts = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            texts = [row["comments"] for row in records[start:start + batch_size]]
            inputs = tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                               return_tensors="pt").to(device)
            output = model(**inputs, output_hidden_states=True, return_dict=True)
            if len(output.hidden_states) != model.config.num_hidden_layers + 1:
                raise ValueError("Unexpected hidden-state count")
            # Exclude embeddings; first-token CLS is what the classifier uses.
            chunks.append(torch.stack([state[:, 0, :].detach().cpu()
                                       for state in output.hidden_states[1:]]))
            logits_parts.append(output.logits.detach().cpu())
            if start == 0 or start + batch_size >= len(records) or start // batch_size % 8 == 0:
                print(f"  forward {min(start + batch_size, len(records))}/{len(records)}", flush=True)
    features = torch.cat(chunks, dim=1)
    logits = torch.cat(logits_parts)
    if not torch.isfinite(logits).all():
        raise ValueError(f"Non-finite logits: {model_path}")
    labels = np.array([int(row["hate"].lower() == "true") for row in records])
    predicted = logits.argmax(dim=-1).numpy()
    p_true = logits.softmax(-1)[:, 1].numpy()
    metrics = {"accuracy": accuracy_score(labels, predicted),
               "macro_f1": f1_score(labels, predicted, labels=[0, 1], average="macro", zero_division=0),
               "precision_true": precision_score(labels, predicted, zero_division=0),
               "recall_true": recall_score(labels, predicted, zero_division=0),
               "f1_true": f1_score(labels, predicted, zero_division=0),
               "predicted_false": int((predicted == 0).sum()),
               "predicted_true": int((predicted == 1).sum()),
               "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
               "probability_true_min": float(p_true.min()),
               "probability_true_max": float(p_true.max())}
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return features, labels, metrics


def plot_heatmap(path, biased, debiased, model_name):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    for ax, matrix, title in zip(axes, (biased, debiased), ("Linear CKA", "Debiased linear CKA")):
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("lightgray")
        artist = ax.imshow(np.ma.masked_invalid(matrix), vmin=-1 if "Debiased" in title else 0,
                           vmax=1, cmap=cmap, interpolation="nearest")
        ticks = np.arange(len(matrix))
        ax.set_xticks(ticks, ticks + 1)
        ax.set_yticks(ticks, ticks + 1)
        ax.set(xlabel="Encoder layer (1-based)", ylabel="Encoder layer (1-based)", title=title)
        for i in ticks:
            for j in ticks:
                value = matrix[i, j]
                ax.text(j, i, f"{value:.2f}" if np.isfinite(value) else "NA",
                        ha="center", va="center", fontsize=6,
                        color="black" if not np.isfinite(value) or value > 0.7 else "white")
        fig.colorbar(artist, ax=ax, shrink=0.8)
    fig.suptitle(model_name + " | CLS representations on identical validation examples")
    fig.savefig(path.with_suffix(".png"), dpi=180)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def write_summary(output, results, manifest):
    eligible = [r for r in results if r["eligible_for_consensus"]]
    votes = Counter(c["remove_layer"] for r in eligible for c in r["candidates"][:3])
    lines = ["# 학습 완료 모델의 층별 CKA 분석", "",
             f"- 입력: `{manifest['data_file']}`; 동일한 {manifest['examples']}개 문장",
             f"- 토큰화 최대 길이: {manifest['max_length']}; 모델 실행: `{manifest['device']}`",
             "- 표현: 각 Encoder 층의 첫 번째 [CLS] 벡터. 임베딩과 분류 헤드는 CKA에서 제외.",
             "- 층 번호는 1부터 시작하며, 모든 모델을 eval 모드에서 재학습 없이 분석.",
             "- 원본 모델 폴더의 모든 파일은 분석 전후 SHA-256 일치 확인. 가중치 변경·저장·층 제거 없음.", "",
             "## 모델별 제거 후보", "",
             "후보 순위는 전체·False 문장·True 문장 각각에서 계산한 인접 층 debiased CKA의 최솟값을 기준으로 한다.",
             "예를 들어 L11 후보는 H10과 H11이 유사하므로 L11의 변환을 생략해 볼 수 있다는 가설이다.",
             "이는 이 분석의 보수적인 후보 선정 규칙이며, 논문이 보장한 제거 기준이나 예상 F1이 아니다.",
             "L1의 입력 [CLS] 임베딩은 문장 간 일정하므로 인접 CLS CKA로 L1 중요도를 평가하지 않는다.", "",
             "| 모델 | 검증 Macro F1 | True Recall | 예측 False / True | 후보 1~3 (점수) | 상태 |",
             "|---|---:|---:|---:|---|---|"]
    for result in results:
        metrics = result["metrics"]
        candidates = ", ".join(f"L{c['remove_layer']} ({c['score']:.4f})"
                               for c in result["candidates"][:3]) or "계산 가능한 후보 없음"
        if not result["eligible_for_consensus"]:
            candidates = "선정 제외: " + candidates
        status = "정상 분석" if result["eligible_for_consensus"] else "한 클래스 예측 또는 퇴화 표현; 공통 후보에서 제외"
        lines.append(f"| {result['model']} | {metrics['macro_f1']:.6f} | {metrics['recall_true']:.6f} | "
                     f"{metrics['predicted_false']} / {metrics['predicted_true']} | {candidates} | {status} |")
    lines += ["", "## 여러 모델에서 반복된 후보", "",
              f"정상 분석 모델 {len(eligible)}개에서 각 상위 3개 후보의 등장 횟수다. 모델들은 독립적인 seed 반복실험이 아니므로 통계적 신뢰도로 해석하지 않는다.", "",
              "| 제거 후보 층 | 상위 3개에 포함된 모델 수 |", "|---|---:|"]
    for layer, count in votes.most_common():
        lines.append(f"| L{layer} | {count} / {len(eligible)} |")
    lines += ["", "## 해석과 다음 검증", "",
              "- 높은 CKA는 표현 중복의 근거이며, 제거해도 분류 성능이 유지된다는 증명은 아니다.",
              "- Linear CKA는 직교 회전과 등방 스케일 변화에 불변이다. 높은 CKA가 두 층의 벡터 값 자체가 같거나 다음 층이 입력을 그대로 받아들일 수 있다는 뜻은 아니다.",
              "- 전체 CKA가 높아도 클래스 간 두 군집만 비슷한 것일 수 있어 클래스별 CKA도 함께 계산했다.",
              "- 일반 linear CKA와 U-centered HSIC 기반 debiased CKA를 모두 저장했다. 후자도 완전히 불편인 비율 추정량은 아니며 음수가 가능하다.",
              "- 중심화 전 대비 중심화 후 에너지 비율이 1e-10 이하인 거의 상수 표현은 CKA를 정의하지 않고 NA/null로 저장했다.",
              "- 단일 클래스만 예측하는 모델은 표현 유사도가 높아도 성공적인 압축 근거로 쓰지 않는다.",
              "- 후보 여러 개를 한꺼번에 제거하지 말고, 모델별 후보를 한 층씩 제거한 뒤 검증 Macro F1과 True Recall을 재평가해야 한다.",
              "- 기존 분류기는 원래 마지막 층에 맞춰 학습되었으므로 특히 상위 층 제거 후 성능을 확인하고, 필요하면 재미세조정한다.",
              "- 이번 결과는 검증 데이터에 한정된다. 테스트 데이터는 읽지 않았으며 최종 설정 선택 후 평가에 사용한다.",
              "- 모델 간 같은 층의 CKA를 계산한 것이 아니라, 각 모델 내부의 층 간 CKA를 비교한 결과다.", "",
              "## 결과 파일", "",
              "- `overview.png`, `overview.svg`: 모든 모델의 전체 문장 debiased CKA",
              "- `<모델>/heatmap.png`, `heatmap.svg`: 일반/보정 CKA 히트맵",
              "- `<모델>/cka_<all|false|true>_<biased|debiased>.csv`: 클래스별 전체 수치",
              "- `<모델>/result.json`: 지표, CKA 행렬, 에너지 비율, 전체 후보 순위",
              "- `manifest.json`: 입력 해시, 설정, 버전, 분석 전후 모델 파일 해시",
              "- `summary.csv`: 모델별 후보 요약", "",
              "## 재실행", "", "프로젝트 루트에서 아래처럼 실행한다. 새 결과 경로를 사용해야 하며 기존 결과 폴더와 모델 폴더는 덮어쓰지 않는다.", "",
              "```powershell", 
              r".\.venv\Scripts\python.exe analyze_cka.py --models base base_augmentation batch_16 batch_64 epochs_25 epochs_75 lr2e-4 lr2e-6 --output-dir analysis/cka/new_run",
              "```", "",
              "## 참고", "",
              "- [CKA 원 논문](https://arxiv.org/abs/1905.00414)",
              "- [저자 제공 CKA 수식·참조 구현](https://colab.research.google.com/github/google-research/google-research/blob/master/representation_similarity/Demo.ipynb)",
              "- [미세조정된 Transformer의 층별 표현 유사도](https://aclanthology.org/2021.blackboxnlp-1.42/)", ""]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "macro_f1", "recall_true", "eligible_for_consensus", "top_remove_layers"])
        for result in results:
            writer.writerow([result["model"], result["metrics"]["macro_f1"], result["metrics"]["recall_true"],
                             result["eligible_for_consensus"],
                             ",".join(str(c["remove_layer"]) for c in result["candidates"][:3])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", type=Path)
    parser.add_argument("--data-file", type=Path, default=ROOT / "korean-hate-speech/preprocessed/validation.tsv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis/cka" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None, help="Smoke tests only; default uses all examples")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 1 or (args.max_samples is not None and args.max_samples < 8):
        parser.error("Positive batch size/length and at least 8 samples are required")
    models = args.models or sorted(p for p in ROOT.iterdir() if p.is_dir()
                                  and (p / "model.safetensors").is_file()
                                  and (p / "training_metadata.json").is_file())
    models = [path.resolve() for path in models]
    if not models or len({p.name for p in models}) != len(models):
        parser.error("Need model folders with unique names")
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("Output directory already exists; choose a new path to preserve previous analysis")
    if any(output == path or path in output.parents for path in models):
        parser.error("Analysis output must be outside every original model folder")
    with args.data_file.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle, delimiter="\t"))
    if args.max_samples:
        records = records[:args.max_samples]
    if not records or any(not r.get("comments", "").strip() or r.get("hate", "").lower() not in ("true", "false") for r in records):
        parser.error("Need nonempty comments and True/False labels")
    labels = np.array([int(r["hate"].lower() == "true") for r in records])
    if min(int((labels == 0).sum()), int((labels == 1).sum())) < 4:
        parser.error("Need at least four examples of each class for debiased CKA")
    torch.set_num_threads(4)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    output.mkdir(parents=True)
    os.environ["MPLCONFIGDIR"] = str(output / ".matplotlib")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import transformers
    started = time.perf_counter()
    manifest = {"data_file": str(args.data_file.resolve()), "data_sha256": file_hash(args.data_file),
                "examples": len(records), "false_examples": int((labels == 0).sum()),
                "true_examples": int((labels == 1).sum()), "max_length": args.max_length,
                "batch_size": args.batch_size, "device": str(device),
                "torch_version": torch.__version__, "transformers_version": transformers.__version__,
                "matplotlib_version": matplotlib.__version__, "model_file_hashes": {}}
    for path in models:
        print(f"Hash original files: {path.name}", flush=True)
        manifest["model_file_hashes"][path.name] = {"before": snapshot_model(path)}
    results = []
    for path in models:
        print(f"Analyze {path.name} ({len(results) + 1}/{len(models)}) on {device}", flush=True)
        features, labels, metrics = collect_features(path, records, device, args.batch_size, args.max_length)
        destination = output / path.name
        destination.mkdir()
        matrices = {}
        result = {"model": path.name, "model_path": str(path), "metrics": metrics,
                  "representation_shape": list(features.shape), "groups": {}}
        for group, mask in (("all", np.ones(len(records), dtype=bool)), ("false", labels == 0), ("true", labels == 1)):
            subset = features[:, torch.from_numpy(mask), :]
            biased, ratios = linear_cka(subset)
            debiased, _ = linear_cka(subset, debiased=True)
            matrices[group] = debiased
            result["groups"][group] = {"count": int(mask.sum()), "biased": biased,
                                        "debiased": debiased, "centered_raw_energy_ratio": ratios}
            write_matrix(destination / f"cka_{group}_biased.csv", biased)
            write_matrix(destination / f"cka_{group}_debiased.csv", debiased)
        result["candidates"] = rank_candidates(matrices)
        result["eligible_for_consensus"] = bool(metrics["predicted_true"] and metrics["predicted_false"]
                                                and result["candidates"])
        plot_heatmap(destination / "heatmap", result["groups"]["all"]["biased"], matrices["all"], path.name)
        write_json(destination / "result.json", result)
        results.append(result)
        print(f"  F1={metrics['macro_f1']:.6f}; top candidates: "
              + ", ".join(f"L{c['remove_layer']}={c['score']:.4f}" for c in result["candidates"][:3])
              + f"; consensus eligible={result['eligible_for_consensus']}", flush=True)
        del features
    columns = min(4, len(results))
    rows = math.ceil(len(results) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.6 * rows), squeeze=False, constrained_layout=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")
    for ax, result in zip(axes.flat, results):
        matrix = result["groups"]["all"]["debiased"]
        artist = ax.imshow(np.ma.masked_invalid(matrix), vmin=-1, vmax=1, cmap=cmap)
        ax.set_title(result["model"] + (" [collapsed]" if not result["eligible_for_consensus"] else ""))
        ticks = np.arange(len(matrix))
        ax.set_xticks(ticks, ticks + 1, fontsize=8)
        ax.set_yticks(ticks, ticks + 1, fontsize=8)
        ax.set_xlabel("Encoder layer")
        ax.set_ylabel("Encoder layer")
    for ax in list(axes.flat)[len(results):]:
        ax.set_visible(False)
    fig.colorbar(artist, ax=list(axes.flat), shrink=0.8, label="Debiased linear CKA")
    fig.savefig(output / "overview.png", dpi=180)
    fig.savefig(output / "overview.svg")
    plt.close(fig)
    for path in models:
        print(f"Verify original files: {path.name}", flush=True)
        snapshot = snapshot_model(path)
        manifest["model_file_hashes"][path.name]["after"] = snapshot
        unchanged = snapshot == manifest["model_file_hashes"][path.name]["before"]
        manifest["model_file_hashes"][path.name]["unchanged"] = unchanged
        if not unchanged:
            write_json(output / "manifest.json", manifest)
            raise RuntimeError(f"Original folder changed during analysis: {path}")
    manifest["elapsed_seconds"] = time.perf_counter() - started
    write_json(output / "manifest.json", manifest)
    write_summary(output, results, manifest)
    print(f"Saved analysis: {output}", flush=True)


if __name__ == "__main__":
    main()
