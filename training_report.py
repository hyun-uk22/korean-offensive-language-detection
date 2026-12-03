"""Timing and Markdown reporting for completed training runs."""

from pathlib import Path
import json
import time

from transformers import TrainerCallback


def synchronize_device(args):
    """Wait for queued CUDA work at timing boundaries; CPU needs no sync."""
    if getattr(getattr(args, "device", None), "type", None) == "cuda":
        import torch

        torch.cuda.synchronize(args.device)


class TrainingTimingCallback(TrainerCallback):
    """Measure training separately from epoch-end evaluation/checkpoint saving.

    With this project's epoch evaluation/save strategy, on_epoch_end runs before
    evaluation and on_save runs after the checkpoint has been written.
    """

    def __init__(self, clock=None, synchronize=None):
        self.clock = clock or time.perf_counter
        self.synchronize = synchronize or synchronize_device
        self.epochs = []
        self._current = None

    def _now(self, args):
        self.synchronize(args)
        return self.clock()

    def on_epoch_begin(self, args, state, control, **kwargs):
        self._finish_epoch(args)
        self._current = {"started": self._now(args), "training_ended": None,
                         "epoch": int(state.epoch or 0) + 1}

    def on_epoch_end(self, args, state, control, **kwargs):
        if self._current is not None:
            self._current["training_ended"] = self._now(args)
            self._current["epoch"] = float(state.epoch)

    def on_save(self, args, state, control, **kwargs):
        if self._current is not None and self._current["training_ended"] is not None:
            self._finish_epoch(args)

    def on_train_end(self, args, state, control, **kwargs):
        self._finish_epoch(args)

    def _finish_epoch(self, args):
        if self._current is None:
            return
        ended = self._now(args)
        training_ended = self._current["training_ended"]
        if training_ended is None:
            training_ended = ended
        training = training_ended - self._current["started"]
        total = ended - self._current["started"]
        row = {
            "epoch": self._current["epoch"],
            "training_seconds": training,
            "evaluation_and_save_seconds": max(0.0, total - training),
            "total_seconds": total,
        }
        self.epochs.append(row)
        self._current = None
        print(f"\n[Epoch {row['epoch']:g} Time] Training: {training:.2f}s | "
              f"Evaluation/save: {row['evaluation_and_save_seconds']:.2f}s | "
              f"Total: {total:.2f}s")

    def summary(self, train_call_wall_seconds, trainer_runtime_seconds):
        return {
            "train_call_wall_seconds": train_call_wall_seconds,
            "trainer_runtime_seconds": trainer_runtime_seconds,
            "training_seconds": sum(row["training_seconds"] for row in self.epochs),
            "epoch_total_seconds": sum(row["total_seconds"] for row in self.epochs),
            "epochs": self.epochs,
        }


def best_checkpoint_epoch(state):
    """Resolve the selected checkpoint's epoch, not the final trainer epoch."""
    checkpoint = state.best_model_checkpoint
    step = getattr(state, "best_global_step", None)
    if step is None and checkpoint:
        name = Path(checkpoint).name
        if name.startswith("checkpoint-") and name.removeprefix("checkpoint-").isdigit():
            step = int(name.removeprefix("checkpoint-"))
    if step is not None:
        for entry in state.log_history:
            if entry.get("step") == step and "eval_macro_f1" in entry and "epoch" in entry:
                return float(entry["epoch"])
    if checkpoint:
        state_path = Path(checkpoint) / "trainer_state.json"
        if state_path.is_file():
            return json.loads(state_path.read_text(encoding="utf-8")).get("epoch")
    return None


def format_duration(seconds):
    if seconds is None:
        return "확인 불가"
    hours, remainder = divmod(round(float(seconds) * 1000), 3_600_000)
    minutes, milliseconds = divmod(remainder, 60_000)
    return f"{float(seconds):.3f}초 ({hours:02d}:{minutes:02d}:{milliseconds / 1000:06.3f})"


def write_training_report(path, *, metadata, validation_metrics, timing):
    """Write validation results for the exact model saved beside this report."""
    best_epoch = metadata["best_epoch"]
    best_epoch_text = f"{best_epoch:g}" if best_epoch is not None else "확인 불가"
    macro_average = metadata.get("metric_average") == "macro"
    lines = [
        "# 학습 결과 보고서", "",
        "## 저장된 최고 성능 모델", "",
        "이 폴더의 가중치는 학습 종료 후 복원한 최고 검증 Macro F1 체크포인트의 모델입니다.",
        "아래 지표는 그 모델을 검증 데이터로 다시 평가한 결과입니다. 테스트 데이터는 사용하지 않았습니다.", "",
        f"- 모델: `{metadata['model_name']}`",
        f"- 최고 체크포인트: `{metadata['best_checkpoint']}`",
        f"- 최고 체크포인트 epoch: {best_epoch_text}",
        f"- 선택 당시 검증 Macro F1: {metadata['best_metric']}",
        f"- 요청 epoch: {metadata['epochs']:g}; 실제 마지막 epoch: {metadata['completed_epochs']:g}",
        f"- 원본 학습 수: {metadata['original_train_rows']}; epoch당 학습 슬롯 수: {metadata['train_rows']}",
        f"- 검증 수: {metadata['validation_rows']}; AEDA: `{metadata['aeda_mode']}`; seed: {metadata['seed']}", "",
        f"- 매 epoch 학습 데이터 전체 재평가: {'켜짐' if metadata.get('train_eval', True) else '꺼짐'}", "",
        "| 최고 모델의 검증 지표 | 값 |", "|---|---:|",
    ]
    metric_rows = [("Loss", "eval_loss"), ("Accuracy", "eval_accuracy")]
    if macro_average:
        # Retain support for reports from the earlier three-class metric schema.
        precision_key = "eval_macro_precision" if "eval_macro_precision" in validation_metrics else "eval_precision"
        recall_key = "eval_macro_recall" if "eval_macro_recall" in validation_metrics else "eval_recall"
        metric_rows += [("Precision (Macro)", precision_key), ("Recall (Macro)", recall_key),
                        ("Macro F1", "eval_macro_f1"), ("Weighted F1", "eval_weighted_f1")]
    else:
        metric_rows += [("Precision (True)", "eval_precision"), ("Recall (True)", "eval_recall"),
                        ("F1 (True)", "eval_f1"), ("Macro F1", "eval_macro_f1")]
    for label, key in metric_rows:
        value = validation_metrics.get(key)
        lines.append(f"| {label} | {value:.6f} |" if value is not None
                     else f"| {label} | 확인 불가 |")
    lines += [
        "", ("Precision·Recall·F1은 모든 클래스의 단순 평균(Macro)입니다. Loss 외 지표는 0~1 범위입니다."
              if macro_average else
              "Precision·Recall·F1은 True 클래스를 기준으로 합니다. Loss 외 지표는 0~1 범위입니다."),
        "최고 checkpoint epoch와 마지막 실행 epoch는 다를 수 있습니다.", "",
        "## 마지막 epoch까지의 전체 시간", "",
        f"- 전체 훈련 실행 시간: **{format_duration(timing['train_call_wall_seconds'])}**",
        f"- 각 epoch의 훈련 구간 합계: {format_duration(timing['training_seconds'])}",
        f"- 각 epoch의 평가·저장 포함 시간 합계: {format_duration(timing['epoch_total_seconds'])}",
        f"- Hugging Face Trainer의 train_runtime: {format_duration(timing['trainer_runtime_seconds'])}", "",
        "전체 훈련 실행 시간은 `trainer.train()` 호출 직전부터 반환 직후까지 측정합니다. "
        "모든 epoch의 데이터 로딩·증강·훈련, 학습 중 평가·체크포인트 저장, 최고 모델 복원을 포함합니다.",
        "초기 데이터 읽기·모델 로딩·사전 토큰화, 훈련 종료 후 최고 모델의 별도 재평가, "
        "최종 모델·보고서 저장은 포함하지 않습니다.",
        "전체 실행 시간은 epoch 구간 밖의 초기화·마무리 비용도 포함하므로 epoch 시간의 합계와 다를 수 있습니다.", "",
        "## Epoch별 시간", "",
        "| Epoch | 훈련 구간(초) | 평가·체크포인트 저장 등(초) | 전체(초) |",
        "|---:|---:|---:|---:|",
    ]
    for row in timing["epochs"]:
        lines.append(f"| {row['epoch']:g} | {row['training_seconds']:.3f} | "
                     f"{row['evaluation_and_save_seconds']:.3f} | {row['total_seconds']:.3f} |")
    lines += [
        "", "훈련 구간은 epoch 시작부터 마지막 훈련 배치 완료까지이며 데이터 로딩·AEDA·순전파·역전파·"
        "가중치 갱신을 포함합니다. GPU 커널만의 실행 시간은 아닙니다.",
        ("현재 epoch 단위 평가·저장 설정에서 평가·저장 구간은 검증 평가, 원본 학습 데이터 평가, "
         "관련 로그 처리와 체크포인트 저장을 포함합니다." if metadata.get("train_eval", True) else
         "현재 epoch 단위 평가·저장 설정에서 평가·저장 구간은 검증 평가, 관련 로그 처리와 "
         "체크포인트 저장을 포함합니다. 학습 데이터 전체 재평가는 수행하지 않았습니다."),
        "각 epoch의 `train_runtime` 평가 로그와 위의 훈련 구간 시간을 혼동하지 않아야 합니다.",
        "소수점 epoch가 표시되면 해당 epoch의 일부까지만 실행된 것입니다.", "",
    ]
    stopping = metadata.get("early_stopping")
    if stopping is not None:
        lines += [
            "## Early stopping", "",
            f"- 활성화: {'켜짐' if stopping['enabled'] else '꺼짐'}; 기준: 검증 Macro F1",
            f"- 최소 훈련 epoch: {stopping['min_epochs']}; 개선 없는 epoch 허용 수: {stopping['patience']}",
            "- 이전 최고 점수보다 엄격히 높아야 개선으로 인정하며, 동일 점수는 개선으로 세지 않습니다.",
            "- 최소 epoch 이전부터 최고 점수와 개선 없는 기간을 추적합니다.",
            f"- 종료 이유: {'검증 Macro F1 개선 없음에 따른 조기 종료' if stopping['stopped_early'] else '최대 epoch 도달'}",
            f"- 저장 가중치: 최고 검증 성능 epoch {best_epoch_text}; 실제 실행 종료 epoch {metadata['completed_epochs']:g}", "",
        ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
