"""Summarize validation metric movement from the first epoch-to-epoch drop."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL_OUTPUT = ROOT / "presentation"
METRICS = ("Precision", "Recall", "Macro F1")


def sources():
    with (HERE / "epoch_runs.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            yield row["scope"], row["condition"], ROOT / row["metadata"]


def epoch_history(metadata):
    out = ROOT / metadata["output_dir"].replace("\\", "/")
    states = list(out.glob("checkpoint-*/trainer_state.json"))
    if not states:
        raise ValueError(f"No trainer state: {out}")
    state = max(states, key=lambda path: int(path.parent.name.split("-")[-1]))
    data = json.loads(state.read_text(encoding="utf-8"))
    history = [row for row in data["log_history"] if "eval_macro_f1" in row]
    completed = int(metadata["completed_epochs"])
    if [row["epoch"] for row in history] != list(range(1, completed + 1)):
        raise ValueError(f"Incomplete epoch history: {state}")
    return history, state.relative_to(ROOT).as_posix()


def measure(history, key):
    changes = [
        (int(left["epoch"]), int(right["epoch"]), left[key], right[key], right[key] - left[key])
        for left, right in zip(history, history[1:])
    ]
    first_drop = next((index for index, change in enumerate(changes) if change[-1] < 0), None)
    return [] if first_drop is None else changes[first_drop:]


def write_csv(name, fields, rows):
    with (LOCAL_OUTPUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_cell(rows):
    values = [row["mean_absolute_change"] for row in rows if row["transition_count"]]
    if not values:
        return f"— (0/{len(rows)})"
    spread = f"{100 * stdev(values):.2f}" if len(values) > 1 else "—"
    return f"{100 * mean(values):.2f} ± {spread} ({len(values)}/{len(rows)})"


def markdown_table(groups, depth_only=False):
    header = "깊이" if depth_only else "조건 | 깊이"
    rule = "---:" if depth_only else "--- | ---:"
    lines = [f"| {header} | Precision | Recall | Macro F1 |", f"| {rule} | ---: | ---: | ---: |"]
    for (condition, depth), by_metric in groups:
        label = f"{depth}층" if depth_only else f"{condition} | {depth}층"
        values = " | ".join(format_cell(by_metric[metric]) for metric in METRICS)
        lines.append(f"| {label} | {values} |")
    return "\n".join(lines)


def main():
    run_rows = []
    transition_rows = []
    grouped = defaultdict(lambda: defaultdict(list))
    for scope, condition, path in sources():
        metadata = json.loads(path.read_text(encoding="utf-8"))
        history, state = epoch_history(metadata)
        depth = metadata.get("num_hidden_layers") or (1 if "topdrop_11" in path.parent.name else 12)
        binary = len(metadata["label_mapping"]) == 2
        basis = "True" if binary else "Macro"
        prefix = "eval_" if binary else "eval_macro_"
        keys = (f"{prefix}precision", f"{prefix}recall", "eval_macro_f1")
        for metric, key in zip(METRICS, keys):
            window = measure(history, key)
            common = {
                "scope": scope, "condition": condition, "run": path.parent.name,
                "depth": depth, "seed": metadata["seed"], "metric": metric,
                "basis": basis if metric != "Macro F1" else "Macro",
            }
            row = {
                **common,
                "completed_epochs": int(metadata["completed_epochs"]),
                "first_drop_from": window[0][0] if window else None,
                "first_drop_to": window[0][1] if window else None,
                "transition_count": len(window),
                "mean_absolute_change": mean(abs(step[-1]) for step in window) if window else None,
                "trainer_state": state,
            }
            run_rows.append(row)
            grouped[scope, condition, depth][metric].append(row)
            for start, end, before, after, change in window:
                transition_rows.append({
                    **common, "from_epoch": start, "to_epoch": end, "from_value": before,
                    "to_value": after, "change": change, "absolute_change": abs(change),
                })

    LOCAL_OUTPUT.mkdir(exist_ok=True)
    write_csv("epoch_변동폭_실행별.csv", list(run_rows[0]), run_rows)
    write_csv("epoch_변동폭_전이별.csv", list(transition_rows[0]), transition_rows)
    old_groups = [(key[1:], value) for key, value in sorted(grouped.items()) if key[0] == "기존 3~7번"]
    new_groups = [(key[1:], value) for key, value in sorted(grouped.items()) if key[0] != "기존 3~7번"]
    totals = [(("기존 3~7번", depth), {
        metric: [row for row in run_rows if row["scope"] == "기존 3~7번" and row["depth"] == depth
                 and row["metric"] == metric] for metric in METRICS
    }) for depth in (1, 12)]

    report = f"""# 첫 하락 이후의 epoch별 검증 지표 변동폭

## 계산 기준

Epoch 1에서 시작해 각 지표에서 처음으로 `다음 값 < 이전 값`인 전이를 찾는다. 그 하락 전이부터 마지막 epoch까지 모든 연속 전이의 절대 차이 `|다음 값 − 이전 값|`를 구한다. 이후 상승이나 동점도 구간에 포함된다.

예를 들어 0.70 → 0.75 → 0.72 → 0.74 → 0.70이면 첫 하락은 2→3 epoch다. 그때부터 절대 차이 0.03, 0.02, 0.04를 평균해 **0.03(3%p)**를 얻는다.

표는 각 실행의 평균 절대 차이를 조건별로 묶은 **평균 ± 표본 표준편차**다. 실행마다 같은 비중을 적용했으며, 괄호는 하락이 관찰된 실행 수 / 완료 실행 수다. 하락이 없는 실행은 평균과 표준편차에서 제외한다. 하락이 관찰된 실행이 한 건이면 표준편차를 `—`로 표시한다. 값의 단위는 **%p / epoch 전이**이며 CSV의 원시 단위는 0~1이다. Precision·Recall은 이진 분류의 `True` 기준과 다중 분류의 Macro 기준을 각 과제에 적용했다.

## 기존 3~7번 전체

{markdown_table(totals, depth_only=True)}

전체 수치는 여러 과제를 묶은 기술 통계이며, 동일 조건에서의 깊이 비교는 아래 표를 참고한다.

## 기존 3~7번 조건별

{markdown_table(old_groups)}

## KHS 이진 1~12층 깊이 탐색

같은 KHS 이진 검증셋의 깊이별 seed 42·43·44, 총 36개 실행을 사용했다. 1~11층은 최근 깊이 탐색 실행이고, 12층은 같은 설정의 기존 Early stopping 실행이다. 위의 기존 3~7번 집계와는 별도로 표시했다.

{markdown_table(new_groups, depth_only=True)}

## 원본 추적

- [실행별 첫 하락 시점과 평균 변동폭](epoch_변동폭_실행별.csv)
- [첫 하락 이후 모든 전이의 전후 값과 절대 차이](epoch_변동폭_전이별.csv)

재집계는 프로젝트 루트에서 `python analysis/khs/analyze_epoch_volatility.py`를 실행한다.
"""
    (LOCAL_OUTPUT / "epoch_첫_하락_이후_검증_지표_변동폭.md").write_text(report, encoding="utf-8")
    print(f"Analyzed {len(run_rows) // len(METRICS)} runs, {len(transition_rows)} metric transitions.")


if __name__ == "__main__":
    main()
