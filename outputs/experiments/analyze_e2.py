"""E2 analysis exactly as pre-registered in FINDINGS.md (problems #2 and #7).

Run from repo root: .venv/Scripts/python outputs/experiments/analyze_e2.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = [42, 43, 44, 45, 46]


def f1_recall(y, s):
    p = s >= 0
    f = []
    for c in (1, 0):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return np.mean(f), p[y == 1].mean()


def per_seed(depth):
    rows = []
    for s in SEEDS:
        d = np.load(HERE / "runs" / f"l{depth}_ce_e30_s{s}.npz")
        m = [f1_recall(d["y_val"], v) for v in d["val"]]
        e = int(np.argmax([x[0] for x in m]))  # original practice: best val argmax macro F1, earliest tie
        rows.append((s, e + 1, *m[e]))
    return rows


def val_metrics(path):
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    return m["eval_macro_f1"], m["eval_recall"]


def main():
    R = {d: per_seed(d) for d in (1, 12)}
    sig = {(d, k): np.std([r[2 + k] for r in R[d]], ddof=1) for d in (1, 12) for k in (0, 1)}  # k0=F1, k1=recall
    out = ["### seed별 값 (원래 방식: 검증 argmax Macro F1 최고 epoch)", "",
           "| 층 | seed | epoch | 검증 Macro F1 | 검증 Recall |", "|---|---:|---:|---:|---:|"]
    for d in (1, 12):
        out += [f"| {d} | {s} | {e} | {f:.4f} | {r:.4f} |" for s, e, f, r in R[d]]
    out += ["", f"σ (ddof=1): 1층 Macro F1 {sig[1, 0]:.4f}, Recall {sig[1, 1]:.4f} / "
                f"12층 Macro F1 {sig[12, 0]:.4f}, Recall {sig[12, 1]:.4f}", ""]

    o = {k: val_metrics(next(ROOT.glob(p + "/validation_metrics.json"))) for k, p in {
        "base": "runs/base", "aeda": "runs/base_augmentation", "b16": "runs/batch_16", "b64": "runs/batch_64",
        "e25": "runs/epochs_25", "e75": "runs/epochs_75", "lr6": "runs/lr2e-6",
        "l2": "models/topdrop_10_*", "l1": "models/topdrop_11_*"}.items()}
    F = lambda k: o[k][0]
    comps = [("C1 base−AEDA", F("base") - F("aeda"), 12, 12, 0), ("C2a base−batch16", F("base") - F("b16"), 12, 12, 0),
             ("C2b batch64−base", F("b64") - F("base"), 12, 12, 0), ("C3a base−epochs25", F("base") - F("e25"), 12, 12, 0),
             ("C3b epochs75−base", F("e75") - F("base"), 12, 12, 0), ("C4 base−lr2e-6", F("base") - F("lr6"), 12, 12, 0),
             ("C5a 12층−1층", F("base") - F("l1"), 12, 1, 0), ("C5b 2층−1층", F("l2") - F("l1"), 1, 1, 0),
             ("C6 12층−1층 Recall", o["base"][1] - o["l1"][1], 12, 1, 1)]
    out += ["### 문제 #2: 원래 단일 seed 비교", "", "| 비교 | Δ | 임계값 1.96·σ_diff | 판정 |", "|---|---:|---:|---|"]
    n_noise = 0
    for name, delta, a, b, k in comps:
        thr = 1.96 * np.hypot(sig[a, k], sig[b, k])
        ok = abs(delta) > thr
        n_noise += not ok
        out.append(f"| {name} | {delta:+.4f} | {thr:.4f} | {'잡음과 구분됨' if ok else '구분 불가'} |")
    out += ["", f"구분 불가 {n_noise}/9 → 문제 #2 {'실제 영향 있음' if n_noise >= 5 else '영향 기준 미달'}", ""]

    rep = {1: val_metrics(ROOT / "outputs/ratio_study/l1_natural/validation_metrics.json"),
           12: val_metrics(ROOT / "outputs/ratio_study/l12_natural/validation_metrics.json")}
    orig = {1: o["l1"], 12: o["base"]}
    out += ["### 문제 #7: 원래 환경 vs 재현 환경 (seed 42, 50 epoch)", "",
            "| 층 | 지표 | 원래 | 재현 | |Δ| | 임계값 1.96·√2·σ | 판정 |", "|---|---|---:|---:|---:|---:|---|"]
    env = False
    for d in (12, 1):
        for k, nm in ((0, "Macro F1"), (1, "Recall")):
            delta, thr = abs(orig[d][k] - rep[d][k]), 1.96 * np.sqrt(2) * sig[d, k]
            env |= delta > thr
            out.append(f"| {d} | {nm} | {orig[d][k]:.4f} | {rep[d][k]:.4f} | {delta:.4f} | {thr:.4f} | "
                       f"{'환경 영향' if delta > thr else '잡음과 구분 불가'} |")
    out += ["", f"→ 문제 #7 {'실제 영향 있음' if env else '환경 효과는 seed 잡음과 구분할 수 없음'}", ""]

    det = HERE / "determinism" / "l1_ce_e30_s42.npz"
    if det.exists():
        a, b = np.load(HERE / "runs" / "l1_ce_e30_s42.npz"), np.load(det)
        diff = max(np.abs(a["val"] - b["val"]).max(), np.abs(a["test"] - b["test"]).max())
        fa, fb = f1_recall(a["y_val"], a["val"][-1]), f1_recall(b["y_val"], b["val"][-1])
        out += ["### 결정성 확인 (같은 환경, l1 ce s42 재실행)", "",
                f"epoch별 log-odds 최대 절대 차이 {diff:.2e} → {'결정적' if diff < 1e-4 else '비결정적'}; "
                f"마지막 epoch 검증 Macro F1 {fa[0]:.4f} vs {fb[0]:.4f}"]
    report = "\n".join(out)
    (HERE / "e2_report.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
