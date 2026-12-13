"""Precision / Recall / Macro F1 (rule A) for the imbalance and hate-offensive experiments.

Run from repo root: .venv/Scripts/python outputs/experiments/analyze_prf.py
Rule A = epoch with best validation Macro F1 at log-odds 0 (P=0.5); test read at that epoch.
Precision/Recall are for the positive class (hate, or offensive for offensive-none).
Writes outputs/experiments/prf_tables.md (tables only; the report text is written by hand).
"""
import csv
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from analyze_rest import HERE, ROOT, SEEDS, boot, ci, load as load_e30, macro_f1, sub, three_way_test  # noqa: E402


def load(depth, loss):
    """E-experiment runs (30 epochs), or 'orig' = original-code baseline (train.py / train_topdrop.py, 50 epochs,
    saved best-val-F1 model; scored by eval_baseline.py) as one-epoch runs whose rule-A epoch is that model."""
    if loss != "orig":
        return load_e30(depth, loss)
    runs = []
    for s in SEEDS:
        z = np.load(HERE / "runs" / f"l{depth}_orig_s{s}.npz")
        runs.append({"depth": depth, "loss": "orig", "seed": s, "T": z["test"], "V": z["val"], "yt": z["y_test"],
                     "yv": z["y_val"], "e_a": 0, "it": np.arange(len(z["y_test"]))})
    return runs


def pr(y, pred):
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1))
    return (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)


def at_a(r, i, rows=None):
    """(y, pred) of run r at rule-A epoch for test sample i; pair runs map full-test indices via sub()."""
    if "pair" in r["loss"] or rows is not None:
        L = sub(r, i, rows)
        return r["yt"][L], r["T"][r["e_a"]][L] >= 0
    return r["yt"][i], r["T"][r["e_a"]][i] >= 0


M = {"P": lambda r, i: pr(*at_a(r, i))[0], "R": lambda r, i: pr(*at_a(r, i))[1],
     "F1": lambda r, i: macro_f1(*(lambda y, p: (y, p.astype(int)))(*at_a(r, i)))}
f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
NAMES = {"orig": "원래 코드 기준", "ce": "E1 기본 학습 (30 epoch)", "weighted": "가중 CE", "oversample": "복제", "undersample": "무작위 축소",
         "undersample_none": "none만 축소", "focal": "focal loss", "ce3": "3분류 학습", "title": "댓글 + 기사 제목"}


def table(R, P, keys, label):
    out = [f"| 층 | {label} | Precision | Recall | Macro F1 |", "|---|---|---:|---:|---:|"]
    out += [f"| {d} | {NAMES.get(l, l)} | {P[f'P_{d}_{l}']:.3f} | {P[f'R_{d}_{l}']:.3f} | {P[f'F1_{d}_{l}']:.3f} |" for d, l in keys]
    return out


def deltas(P, D, N, pairs):
    out = ["| 비교 | ΔPrecision [95% CI] | ΔRecall [95% CI] | ΔMacro F1 [95% CI] |", "|---|---|---|---|"]
    for (d, a), (d2, b) in pairs:
        lab = f"{NAMES.get(a, a)} {d}층 − {d2}층" if a == b else f"{d}층 {NAMES.get(a, a)} − {NAMES.get(b, b)}"
        out.append(f"| {lab} | " + " | ".join(
            f(ci(P, D, N, {f"{m}_{d}_{a}": 1, f"{m}_{d2}_{b}": -1})) for m in M) + " |")
    return out


def conds_for(R):
    return {f"{m}_{d}_{l}": (f"{d}{l}", rs, fn) for (d, l), rs in R.items() for m, fn in M.items()}


def imbalance():
    keys = [(1, "orig"), (1, "ce"), (1, "weighted"), (1, "oversample"), (1, "undersample"), (1, "undersample_none"),
            (1, "focal"), (1, "ce3"), (12, "orig"), (12, "ce"), (12, "weighted"), (12, "focal"), (12, "ce3"), (12, "title")]
    R = {k: load(*k) for k in keys}
    P, D, N = boot(conds_for(R))
    out = ["## 불균형 실험 + E14: 조건별 (테스트, 규칙 A, seed 5개 평균)", ""] + table(R, P, keys, "조건")
    vs = [((d, l), (d, "orig")) for d, l in keys if l != "orig"]
    vs += [((1, "oversample"), (1, "weighted")), ((1, "undersample"), (1, "weighted")),
           ((1, "undersample_none"), (1, "undersample"))]
    out += ["", "## 차이 (95% CI, 계층 bootstrap 2,000회)", ""] + deltas(P, D, N, vs)
    return out, R


def three_class(R):
    lab = three_way_test()
    out = ["", "## E10 3분류 argmax: 클래스별 (테스트, 규칙 A epoch, seed 5개 평균)", "",
           "| 층 | 클래스 | Precision | Recall | F1 |", "|---|---|---:|---:|---:|"]
    for d in (1, 12):
        S = np.zeros((3, 3))
        for r in R[d, "ce3"]:
            pred = np.load(HERE / "runs" / f"l{d}_ce3_e30_s{r['seed']}.npz")["test_logits"][r["e_a"]].argmax(1)
            for c in range(3):
                p, rc = pr((lab == c).astype(int), pred == c)
                S[c] += np.array([p, rc, 2 * p * rc / (p + rc) if p + rc else 0]) / 5
        out += [f"| {d} | {n} | {S[c, 0]:.3f} | {S[c, 1]:.3f} | {S[c, 2]:.3f} |" for c, n in enumerate(("none", "offensive", "hate"))]
        out.append(f"| {d} | 3분류 Macro F1 | | | {S[:, 2].mean():.3f} |")
    return out


def boundary():
    pairs = {"pair_ho": "hate–offensive", "pair_hn": "hate–none", "pair_on": "offensive–none"}
    R = {(d, l): load(d, l) for d in (1, 12) for l in pairs}
    P, D, N = boot(conds_for(R), n=837)
    out = ["", "## E13 경계별 전용 모델 (테스트, 규칙 A, seed 5개 평균; 양성 = 앞쪽 클래스)", "",
           "| 경계 | 테스트 수 (양성) | 층 | Precision | Recall | Macro F1 |", "|---|---|---|---:|---:|---:|"]
    npos = {"pair_ho": "470 (hate 213)", "pair_hn": "580 (hate 213)", "pair_on": "624 (offensive 257)"}
    for l, nm in pairs.items():
        out += [f"| {nm} | {npos[l]} | {d} | {P[f'P_{d}_{l}']:.3f} | {P[f'R_{d}_{l}']:.3f} | {P[f'F1_{d}_{l}']:.3f} |" for d in (1, 12)]
    NAMES.update(pairs)
    cmp = [((12, l), (1, l)) for l in pairs] + [((d, o), (d, "pair_ho")) for d in (1, 12) for o in ("pair_hn", "pair_on")]
    out += ["", "### E13 차이 (95% CI)", ""] + deltas(P, D, N, cmp)
    # reference: full-data models applied to the same pair rows (exploratory)
    lab = three_way_test()
    out += ["", "### 참고: 전체 데이터 모델(규칙 A)을 같은 경계 테스트 행에 적용", "",
            "| 모델 | 경계 | Precision | Recall | Macro F1 |", "|---|---|---:|---:|---:|"]
    for d, l in [(1, "orig"), (12, "orig"), (1, "ce"), (12, "ce"), (1, "ce3"), (12, "ce3")]:
        for (a, b), nm in (((2, 1), "hate–offensive"), ((2, 0), "hate–none"), ((1, 0), "offensive–none")):
            rows = (lab == a) | (lab == b)
            vals = []
            for r in load(d, l):
                y = (lab[rows] == a).astype(int)
                s = r["T"][r["e_a"]][rows]
                if a == 1:  # offensive-none: positive = offensive; full-data models only score hate -> use 3-class offensive logit if available
                    if l != "ce3":
                        continue
                    lg = np.load(HERE / "runs" / f"l{d}_ce3_e30_s{r['seed']}.npz")["test_logits"][r["e_a"]][rows]
                    s = lg[:, 1] - lg[:, 0]
                p = s >= 0
                vals.append((*pr(y, p), macro_f1(y, p.astype(int))))
            if vals:
                v = np.mean(vals, 0)
                out.append(f"| {d}층 {NAMES.get(l, l)} | {nm} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} |")
    return out


def title_ho(R):
    lab = three_way_test(); ho = lab > 0
    rows_fn = lambda i: np.arange(837)[ho] if isinstance(i, slice) else i[ho[i]]
    def mk(k):
        def m(r, i):
            L = rows_fn(i); y = (lab[L] == 2).astype(int); p = r["T"][r["e_a"]][L] >= 0
            return {"P": pr(y, p)[0], "R": pr(y, p)[1], "F1": macro_f1(y, p.astype(int))}[k]
        return m
    C = {f"{k}_12_{l}": (l, R[12, l], mk(k)) for l in ("orig", "ce", "title") for k in M}
    P, D, N = boot(C)
    out = ["", "## E14 hate–offensive 행만 (테스트 470개, 양성 hate, 규칙 A)", "",
           "| 조건 | Precision | Recall | Macro F1 |", "|---|---:|---:|---:|"]
    out += [f"| {NAMES[l]} | {P[f'P_12_{l}']:.3f} | {P[f'R_12_{l}']:.3f} | {P[f'F1_12_{l}']:.3f} |" for l in ("orig", "ce", "title")]
    out += ["", "| 비교 | ΔPrecision | ΔRecall | ΔMacro F1 |", "|---|---|---|---|"]
    out += [f"| {NAMES[l]} − 원래 코드 기준 | " + " | ".join(f(ci(P, D, N, {f"{k}_12_{l}": 1, f"{k}_12_orig": -1})) for k in M) + " |"
            for l in ("ce", "title")]
    return out


def ce3_toxic(d):
    """E10 3-class runs re-scored as hate+offensive vs none: log-odds = logsumexp(offensive, hate) - none;
    rule-A epoch re-chosen on validation for this task."""
    orig = {r["comments"]: r["hate"] for sp in ("train", "dev") for r in csv.DictReader(
        open(ROOT / f"korean-hate-speech/labeled/{sp}.tsv", encoding="utf-8-sig"), delimiter="\t")}
    yv = np.array([orig[r["comments"]] != "none" for r in csv.DictReader(
        open(ROOT / "korean-hate-speech/preprocessed/validation.tsv", encoding="utf-8-sig"), delimiter="\t")]).astype(int)
    yt = (three_way_test() > 0).astype(int)
    runs = []
    for r in load_e30(d, "ce3"):
        z = np.load(HERE / "runs" / f"l{d}_ce3_e30_s{r['seed']}.npz")
        lo = lambda L: np.logaddexp(L[..., 1], L[..., 2]) - L[..., 0]
        V, T = lo(z["val_logits"]), lo(z["test_logits"])
        assert ((z["y_val"] == 1) <= (yv == 1)).all()  # every hate row is toxic (row order check)
        e = int(np.argmax([macro_f1(yv, (v >= 0).astype(int)) for v in V]))
        runs.append({**r, "loss": "ce3_toxic", "V": V, "T": T, "yv": yv, "yt": yt, "e_a": e})
    return runs


def toxic():
    """E16: hate+offensive (positive) vs none on all 837 test rows."""
    lab = three_way_test()
    R = {(d, l): (load_e30(d, l) if l == "toxic" else ce3_toxic(d) if l == "ce3_toxic" else load(d, l))
         for d in (1, 12) for l in ("toxic", "ce3_toxic", "orig")}
    for d in (1, 12):
        for l in ("toxic", "ce3_toxic"):
            assert all((r["yt"] == (lab > 0)).all() for r in R[d, l]), (d, l)
    P, D, N = boot(conds_for(R), n=837)
    NAMES.update(toxic="E16 전용 이진 모델", ce3_toxic="E10 3분류 모델 재채점")
    out = ["", "## E16 hate+offensive vs none (테스트 837개, 양성 hate+offensive 470, 규칙 A, seed 5개 평균)", "",
           "| 층 | 모델 | Precision | Recall | Macro F1 |", "|---|---|---:|---:|---:|"]
    out += [f"| {d} | {NAMES[l]} | {P[f'P_{d}_{l}']:.3f} | {P[f'R_{d}_{l}']:.3f} | {P[f'F1_{d}_{l}']:.3f} |"
            for l in ("toxic", "ce3_toxic") for d in (1, 12)]
    out += ["", "### E16 차이 (95% CI)", ""] + deltas(P, D, N, [((12, "toxic"), (1, "toxic"))] +
                                                     [((d, "toxic"), (d, "ce3_toxic")) for d in (1, 12)])
    out += ["", "### 과제 난이도 비교: hate+offensive vs none (E16) − hate vs 나머지 (원래 코드 기준), 같은 테스트 837개", "",
            "| 층 | ΔMacro F1 [95% CI] |", "|---|---|"]
    out += [f"| {d} | {f(ci(P, D, N, {f'F1_{d}_toxic': 1, f'F1_{d}_orig': -1}))} |" for d in (1, 12)]
    out += ["", "### 원래 클래스별 양성 판정 비율 (규칙 A, seed 평균; hate·offensive는 탐지율, none은 오탐률)", "",
            "| 층 | 모델 | hate (213) | offensive (257) | none (367) |", "|---|---|---:|---:|---:|"]
    for l in ("toxic", "ce3_toxic"):
        for d in (1, 12):
            v = np.mean([[np.mean(r["T"][r["e_a"]][lab == c] >= 0) for c in (2, 1, 0)] for r in R[d, l]], 0)
            out.append(f"| {d} | {NAMES[l]} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} |")
    return out


def bias_rule():
    rows = [r for sp in ("train", "dev") for r in csv.DictReader(
        open(ROOT / f"korean-hate-speech/labeled/{sp}.tsv", encoding="utf-8-sig"), delimiter="\t") if r["hate"] != "none"]
    y = np.array([r["hate"] == "hate" for r in rows]).astype(int); p = np.array([r["bias"] != "none" for r in rows])
    pp, rr = pr(y, p)
    return ["", "## 편향 라벨 규칙 (bias ≠ none → hate), hate+offensive 4,721개", "",
            "| Precision | Recall | Macro F1 |", "|---:|---:|---:|", f"| {pp:.3f} | {rr:.3f} | {macro_f1(y, p.astype(int)):.3f} |"]


def selftest():
    y = np.array([1, 1, 0, 0, 1]); p = np.array([True, False, True, False, True])
    assert pr(y, p) == (2 / 3, 2 / 3) and pr(y, np.zeros(5, bool)) == (0.0, 0.0)


if __name__ == "__main__":
    selftest()
    out, R = imbalance()
    out += three_class(R) + title_ho(R) + boundary() + bias_rule() + toxic()
    (HERE / "prf_tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("written", HERE / "prf_tables.md")
