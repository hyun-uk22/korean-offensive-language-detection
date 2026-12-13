"""E1 analysis exactly as pre-registered in FINDINGS.md (problem #1).

Run from repo root: .venv/Scripts/python outputs/experiments/analyze_e1.py
Epochs are chosen on validation only; test is read only at the chosen epochs.
"""
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

RUNS = Path(__file__).resolve().parent / "runs"
SEEDS = [42, 43, 44, 45, 46]
B = 2000


def macro_f1_argmax(y, s):
    p = s >= 0
    f = []
    for c in (1, 0):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return np.mean(f)


def load(depth):
    out = []
    for s in SEEDS:
        d = np.load(RUNS / f"l{depth}_ce_e30_s{s}.npz")
        yv, yt, V, T = d["y_val"], d["y_test"], d["val"], d["test"]
        vf1 = np.array([macro_f1_argmax(yv, v) for v in V])
        vauc = np.array([roc_auc_score(yv, v) for v in V])
        e_f1, e_auc = int(np.argmax(vf1)), int(np.argmax(vauc))  # argmax = earliest on ties
        out.append({"seed": s, "e_f1": e_f1, "e_auc": e_auc, "vauc": vauc, "vf1": vf1,
                    "t_f1": T[e_f1], "t_auc": T[e_auc], "yt": yt})
    return out


def main():
    R = {d: load(d) for d in (1, 12)}
    yt = R[1][0]["yt"]
    A = lambda r, k, idx=slice(None): roc_auc_score(yt[idx], r[k][idx])

    lines = ["| 층 | seed | e_F1 | e_AUC | 검증 AUC@e_F1 | 검증 AUC 최고 | 테스트 A_F1 | 테스트 A_AUC |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for d in (1, 12):
        for r in R[d]:
            lines.append(f"| {d} | {r['seed']} | {r['e_f1'] + 1} | {r['e_auc'] + 1} | {r['vauc'][r['e_f1']]:.3f} | "
                         f"{r['vauc'].max():.3f} | {A(r, 't_f1'):.3f} | {A(r, 't_auc'):.3f} |")

    point = {k: np.mean([A(r, k) for r in R[12]]) - np.mean([A(r, k) for r in R[1]]) for k in ("t_f1", "t_auc")}
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(B):
        idx = rng.integers(0, len(yt), len(yt))
        pick = {d: [R[d][i] for i in rng.integers(0, 5, 5)] for d in (1, 12)}
        m = {(d, k): np.mean([A(r, k, idx) for r in pick[d]]) for d in (1, 12) for k in ("t_f1", "t_auc")}
        df1, dauc = m[12, "t_f1"] - m[1, "t_f1"], m[12, "t_auc"] - m[1, "t_auc"]
        boot.append((df1, dauc, dauc - df1))
    lo, hi = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
    D_F1, D_AUC = point["t_f1"], point["t_auc"]
    r1 = np.sign(D_F1) != np.sign(D_AUC) and not (lo[1] <= 0 <= hi[1])
    r2 = not (lo[2] <= 0 <= hi[2])

    lines += ["", "| 측정 | 점추정 | 95% CI |", "|---|---:|---|",
              f"| D_F1 (12−1, F1 기준 epoch) | {D_F1:+.4f} | [{lo[0]:+.4f}, {hi[0]:+.4f}] |",
              f"| D_AUC (12−1, AUC 기준 epoch) | {D_AUC:+.4f} | [{lo[1]:+.4f}, {hi[1]:+.4f}] |",
              f"| D_AUC − D_F1 | {D_AUC - D_F1:+.4f} | [{lo[2]:+.4f}, {hi[2]:+.4f}] |",
              "", f"R1: {'충족' if r1 else '불충족'} / R2: {'충족' if r2 else '불충족'} → "
              f"{'문제 #1 실제 영향 있음' if (r1 or r2) else '우연과 구분할 수 없음'}", ""]
    for d in (1, 12):
        early = sum(r["e_auc"] < r["e_f1"] and r["vauc"].max() - r["vauc"][r["e_f1"]] >= 0.01 for r in R[d])
        curve = np.mean([r["vauc"] for r in R[d]], axis=0)
        lines.append(f"- {d}층: 검증 AUC가 e_F1보다 일찍 0.01 이상 높게 정점을 찍은 seed {early}/5. "
                     f"평균 검증 AUC 곡선(epoch 1,2,3,5,10,15,20,30): "
                     + ", ".join(f"{curve[e - 1]:.3f}" for e in (1, 2, 3, 5, 10, 15, 20, 30)))
    report = "\n".join(lines)
    (RUNS.parent / "e1_report.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
