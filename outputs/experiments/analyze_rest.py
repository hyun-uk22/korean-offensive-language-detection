"""E3, E4, E5, E7 analyses exactly as pre-registered in FINDINGS.md.

Run from repo root: .venv/Scripts/python outputs/experiments/analyze_rest.py {e3|e4|e5|e7}
Epochs/thresholds are chosen on validation only; test is read at the chosen points.
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = [42, 43, 44, 45, 46]
B = 2000


# ---------- metrics ----------
def macro_f1(y, pred):
    f = []
    for c in (1, 0):
        tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f))


def best_threshold(y, s):
    """Threshold t (predict True if s >= t) maximizing macro F1 over all unique scores. Returns (t, f1)."""
    o = np.argsort(-s, kind="stable"); ss, yy = s[o], y[o]
    P, N = yy.sum(), len(yy) - yy.sum()
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    last = np.r_[ss[1:] != ss[:-1], True]  # end of each tie group
    tp, fp, thr = tp[last], fp[last], ss[last]
    fn, tn = P - tp, N - fp
    f1 = (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


# ---------- runs ----------
def load(depth, loss):
    runs = []
    for s in SEEDS:
        z = np.load(HERE / "runs" / f"l{depth}_{loss}_e30_s{s}.npz")
        V, T, yv, yt = z["val"], z["test"], z["y_val"], z["y_test"]
        vauc = np.array([roc_auc_score(yv, v) for v in V])
        vf1 = np.array([macro_f1(yv, (v >= 0).astype(int)) for v in V])
        tuned = [best_threshold(yv, v) for v in V]
        runs.append({"depth": depth, "loss": loss, "seed": s, "V": V, "T": T, "yv": yv, "yt": yt,
                     "it": z["idx_test"] if "idx_test" in z.files else np.arange(len(yt)),
                     "train_sec": z["train_sec"], "e_auc": int(np.argmax(vauc)), "e_a": int(np.argmax(vf1)),
                     "e_b": int(np.argmax([t[1] for t in tuned])), "tuned": tuned, "vauc": vauc, "vf1": vf1})
    return runs


def boot(conds, rng=np.random.default_rng(0), n=None):
    """conds: {name: (group, runs, metric(run, idx))}. Seeds resampled per group within depth strata;
    test rows resampled once per iteration and shared (paired). Returns point estimates and [B, k] draws."""
    names = list(conds)
    n = n or len(next(iter(conds.values()))[1][0]["yt"])
    point = {k: np.mean([m(r, slice(None)) for r in runs]) for k, (g, runs, m) in conds.items()}
    draws = np.empty((B, len(names)))
    for b in range(B):
        idx = rng.integers(0, n, n)
        pick = {}
        for k, (g, runs, m) in conds.items():
            if g not in pick:
                strata = {}
                for i, r in enumerate(runs):
                    strata.setdefault(r["depth"], []).append(i)
                pick[g] = [int(rng.choice(v)) for v in strata.values() for _ in v]
            draws[b, names.index(k)] = np.mean([m(runs[i], idx) for i in pick[g]])
    return point, draws, names


def ci(point, draws, names, w):
    """Linear contrast sum(w[name] * cond): point estimate and 95% CI."""
    p = sum(c * point[k] for k, c in w.items())
    d = sum(c * draws[:, names.index(k)] for k, c in w.items())
    lo, hi = np.percentile(d, [2.5, 97.5])
    return p, lo, hi


fmt = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"
auc_at = lambda e: lambda r, i: roc_auc_score(r["yt"][i], r["T"][r[e]][i])


def rate(e, cls):  # TPR (cls=1) or TNR (cls=0) at threshold 0, epoch key e
    return lambda r, i: float(np.mean((r["T"][r[e]][i] >= 0)[r["yt"][i] == 1] == 1)) if cls == 1 else \
        float(np.mean((r["T"][r[e]][i] >= 0)[r["yt"][i] == 0] == 0))


f1_a = lambda r, i: macro_f1(r["yt"][i], (r["T"][r["e_a"]][i] >= 0).astype(int))
f1_b = lambda r, i: macro_f1(r["yt"][i], (r["T"][r["e_b"]][i] >= r["tuned"][r["e_b"]][0]).astype(int))


def add_rule_c(r):
    rng = np.random.default_rng(0)
    h1 = np.zeros(len(r["yv"]), bool)
    for c in (0, 1):
        ix = rng.permutation(np.where(r["yv"] == c)[0]); h1[ix[:len(ix) // 2]] = True
    e = int(np.argmax([best_threshold(r["yv"][h1], v[h1])[1] for v in r["V"]]))
    r["e_c"], r["t_c"] = e, best_threshold(r["yv"][~h1], r["V"][e][~h1])[0]
    r["vf1_c"] = macro_f1(r["yv"][~h1], (r["V"][e][~h1] >= r["t_c"]).astype(int))


f1_c = lambda r, i: macro_f1(r["yt"][i], (r["T"][r["e_c"]][i] >= r["t_c"]).astype(int))


# ---------- experiments ----------
def e3():
    R = {(d, l): load(d, l) for d, l in [(1, "ce"), (12, "ce"), (1, "weighted"), (12, "weighted"), (1, "oversample")]}
    out = ["### 실행별 선택 epoch (검증 AUC 최고 / 원래 방식)", "", "| 조건 | e_AUC | e_A |", "|---|---|---|"]
    for (d, l), rs in R.items():
        out.append(f"| {d}층 {l} | {' / '.join(str(r['e_auc'] + 1) for r in rs)} | {' / '.join(str(r['e_a'] + 1) for r in rs)} |")
    conds = {}
    for (d, l), rs in R.items():
        g = f"{d}{l}"
        conds[f"auc_{d}_{l}"] = (g, rs, auc_at("e_auc"))
        conds[f"tpr_{d}_{l}"] = (g, rs, rate("e_a", 1))
        conds[f"tnr_{d}_{l}"] = (g, rs, rate("e_a", 0))
        conds[f"f1a_{d}_{l}"] = (g, rs, f1_a)
    P, D, N = boot(conds)
    out += ["", "### 조건별 평균 (테스트)", "", "| 조건 | AUC@e_AUC | TPR@A | TNR@A | Macro F1@A |", "|---|---:|---:|---:|---:|"]
    for d, l in R:
        out.append(f"| {d}층 {l} | {P[f'auc_{d}_{l}']:.4f} | {P[f'tpr_{d}_{l}']:.3f} | {P[f'tnr_{d}_{l}']:.3f} | {P[f'f1a_{d}_{l}']:.4f} |")
    out += ["", "### Q2 판정: 가중 CE − CE", "", "| 층 | ΔAUC [95% CI] | 판정 | ΔTPR@A | ΔTNR@A | ΔF1@A |", "|---|---|---|---|---|---|"]
    for d in (1, 12):
        t = ci(P, D, N, {f"auc_{d}_weighted": 1, f"auc_{d}_ce": -1})
        verdict = ("비율 보정은 구분 능력과 무관 (확인)" if t[1] <= 0 <= t[2] and -0.01 <= t[1] and t[2] <= 0.01
                   else "비율 보정이 구분 능력을 바꿈" if not t[1] <= 0 <= t[2] else "결론 불가")
        sub = [fmt(ci(P, D, N, {f"{m}_{d}_weighted": 1, f"{m}_{d}_ce": -1})) for m in ("tpr", "tnr", "f1a")]
        out.append(f"| {d} | {fmt(t)} | {verdict} | " + " | ".join(sub) + " |")
    out.append(f"\n교호작용 ΔAUC_12 − ΔAUC_1: {fmt(ci(P, D, N, {'auc_12_weighted': 1, 'auc_12_ce': -1, 'auc_1_weighted': -1, 'auc_1_ce': 1}))}")
    t = ci(P, D, N, {"auc_1_oversample": 1, "auc_1_weighted": -1})
    out += ["", "### 문제 #3 판정 (1층): 복제 − 가중 CE", "",
            f"ΔAUC {fmt(t)} → {'복제와 가중 loss가 다른 결과 (문제 #3 실제 영향)' if not t[1] <= 0 <= t[2] else '영향 확인 안 됨'}"]
    for l, spe in (("weighted", 210), ("oversample", 318)):
        e = np.array([r["e_auc"] + 1 for r in R[1, l]])
        out.append(f"- 1층 {l}: 검증 AUC 최고 epoch 평균 {e.mean():.1f} (epoch당 {spe} step → 최고점까지 평균 {e.mean() * spe:.0f} step)")
    return out


def e4():
    R = {(d, l): load(d, l) for d in (1, 12) for l in ("ce", "weighted")}
    for rs in R.values():
        for r in rs:
            add_rule_c(r)
    ce_all = R[1, "ce"] + R[12, "ce"]
    conds = {f"{k}_{d}_{l}": (f"{d}{l}", R[d, l], fn) for (d, l) in R for k, fn in (("A", f1_a), ("B", f1_b), ("C", f1_c))}
    conds.update({"B_all": ("all", ce_all, f1_b), "C_all": ("all", ce_all, f1_c)})
    P, D, N = boot(conds)
    out = ["### 규칙별 테스트 Macro F1 (seed 5개 평균)", "", "| 조건 | A (0.5) | B (검증셋 하나) | C (검증셋 둘로 나눔) | B 낙관 편향 | C 낙관 편향 |",
           "|---|---:|---:|---:|---:|---:|"]
    for d, l in R:
        rs = R[d, l]
        ob = np.mean([r["tuned"][r["e_b"]][1] - f1_b(r, slice(None)) for r in rs])
        oc = np.mean([r["vf1_c"] - f1_c(r, slice(None)) for r in rs])
        out.append(f"| {d}층 {l} | {P[f'A_{d}_{l}']:.4f} | {P[f'B_{d}_{l}']:.4f} | {P[f'C_{d}_{l}']:.4f} | {ob:+.4f} | {oc:+.4f} |")
    out.append("\n선택된 epoch(B)와 임계값 P(True):")
    for d, l in R:
        out.append(f"- {d}층 {l}: " + ", ".join(f"e{r['e_b'] + 1}/{1 / (1 + np.exp(-r['tuned'][r['e_b']][0])):.3f}" for r in R[d, l]))
    t = ci(P, D, N, {"B_12_ce": 1, "B_1_ce": -1})
    v = "동등" if -0.02 <= t[1] and t[2] <= 0.02 else "12층 우위" if t[1] > 0 else "결론 불가"
    out += ["", f"**Q1 (F1, CE, 규칙 B):** 12층 − 1층 = {fmt(t)} → {v}"]
    t = ci(P, D, N, {"B_12_ce": 1, "A_12_ce": -1})
    out.append(f"**E1의 남은 질문 (12층 CE):** B − A = {fmt(t)} → {'원본 지표로도 과소평가' if t[1] > 0 else '과소평가 확인 안 됨'}")
    t1 = ci(P, D, N, {"B_1_ce": 1, "A_1_ce": -1})
    out.append(f"  (참고: 1층 CE의 B − A = {fmt(t1)})")
    t = ci(P, D, N, {"C_all": 1, "B_all": -1})
    out.append(f"**문제 #8 (CE 10개):** C − B = {fmt(t)} → {'검증셋 이중 사용이 실제 손해' if t[1] > 0 else '손해 확인 안 됨'}")
    t = ci(P, D, N, {"B_12_weighted": 1, "B_1_weighted": -1})
    out.append(f"(보조) 가중 CE에서 규칙 B의 12층 − 1층 = {fmt(t)}")
    return out


def e5():
    out = ["### 원본 기록 (F1 기준 최고 epoch까지의 학습 구간 시간)", ""]
    for name, path in (("12층 runs/base", "runs/base"), ("1층 topdrop_11", "models/topdrop_11_*")):
        rep = next(ROOT.glob(path + "/training_report.md")).read_text(encoding="utf-8")
        best = int(float(re.search(r"최고 체크포인트 epoch: ([\d.]+)", rep).group(1)))
        rows = [(int(a), float(b)) for a, b in re.findall(r"^\| (\d+) \| ([\d.]+) \|", rep, re.M)]
        to_best, total = sum(t for e, t in rows if e <= best), sum(t for e, t in rows)
        out.append(f"- {name}: 최고 epoch {best}, 최고점까지 {to_best:.0f}초 / 50 epoch 전체 {total:.0f}초")
    out += ["", "### E1 기록 (seed 5개 평균, 학습 구간 시간)", ""]
    res = {}
    for d in (1, 12):
        rs = load(d, "ce")
        for k, lab in (("e_a", "원래 방식(A)"), ("e_auc", "AUC 기준")):
            res[d, k] = np.mean([r["train_sec"][:r[k] + 1].sum() for r in rs])
            out.append(f"- {d}층 {lab}: 평균 epoch {np.mean([r[k] + 1 for r in rs]):.1f}, 최고점까지 {res[d, k]:.0f}초")
        out.append(f"- {d}층 30 epoch 전체: {np.mean([r['train_sec'].sum() for r in rs]):.0f}초")
    out += ["", f"12층/1층 비율: 원래 방식 {res[12, 'e_a'] / res[1, 'e_a']:.1f}배, AUC 기준 {res[12, 'e_auc'] / res[1, 'e_auc']:.1f}배"]
    return out


def e7():
    rs = load(1, "ce") + load(12, "ce")
    yt = rs[0]["yt"]
    preds = np.array([(r["T"][r["e_b"]] >= r["tuned"][r["e_b"]][0]) for r in rs])
    missed = np.where((yt == 1) & (~preds.any(0)))[0]
    test = list(csv.DictReader(open(ROOT / "korean-hate-speech/preprocessed/test.tsv", encoding="utf-8"), delimiter="\t"))
    src = {}
    for split in ("train", "dev"):
        rows = list(csv.DictReader(open(ROOT / f"korean-hate-speech/labeled/{split}.tsv", encoding="utf-8-sig"), delimiter="\t"))
        titles = (ROOT / f"korean-hate-speech/news_title/{split}.news_title.txt").read_text(encoding="utf-8").splitlines()
        assert len(rows) == len(titles), split
        src.update({r["comments"]: t.strip('"') for r, t in zip(rows, titles)})
    pick = np.sort(np.random.default_rng(0).choice(missed, 50, replace=False)) if len(missed) > 50 else missed
    sig = lambda x: 1 / (1 + np.exp(-x))
    p1 = sig(np.array([r["T"][r["e_b"]] for r in rs[:5]])).mean(0)
    p12 = sig(np.array([r["T"][r["e_b"]] for r in rs[5:]])).mean(0)
    path = HERE / "e7_review.tsv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["no", "comments", "news_title", "bias", "p_true_1layer", "p_true_12layer",
                    "분류(라벨노이즈/정말어려움/맥락필요/기타)", "메모"])
        for n, i in enumerate(pick, 1):
            w.writerow([n, test[i]["comments"], src[test[i]["comments"]], test[i]["bias"], f"{p1[i]:.3f}", f"{p12[i]:.3f}", "", ""])
    all_hate = int(yt.sum())
    each = preds[:, yt == 1].mean(1)
    return [f"- 테스트 hate {all_hate}개 중 CE 모델 10개가 모두 놓친 문장: **{len(missed)}개 ({len(missed) / all_hate:.1%})**",
            f"- 모델별 테스트 TPR(규칙 B): 1층 {np.round(each[:5], 3).tolist()}, 12층 {np.round(each[5:], 3).tolist()}",
            f"- 검토용 {len(pick)}개 → `{path.relative_to(ROOT)}`"]


def e8():
    R = {l: load(1, l) for l in ("ce", "weighted", "undersample")}
    conds = {}
    for l, rs in R.items():
        conds.update({f"auc_{l}": (l, rs, auc_at("e_auc")), f"tpr_{l}": (l, rs, rate("e_a", 1)),
                      f"tnr_{l}": (l, rs, rate("e_a", 0)), f"f1a_{l}": (l, rs, f1_a)})
    P, D, N = boot(conds)
    out = ["### E8 조건별 (1층, 테스트, seed 5개 평균)", "",
           "| 조건 | e_AUC | AUC@e_AUC (seed σ) | TPR@A | TNR@A | Macro F1@A |", "|---|---|---:|---:|---:|---:|"]
    for l, rs in R.items():
        sd = np.std([roc_auc_score(r["yt"], r["T"][r["e_auc"]]) for r in rs], ddof=1)
        out.append(f"| {l} | {' / '.join(str(r['e_auc'] + 1) for r in rs)} | {P[f'auc_{l}']:.4f} ({sd:.4f}) | "
                   f"{P[f'tpr_{l}']:.3f} | {P[f'tnr_{l}']:.3f} | {P[f'f1a_{l}']:.4f} |")
    t = ci(P, D, N, {"auc_undersample": 1, "auc_ce": -1})
    v = ("구분 능력은 바뀌지 않음" if t[1] <= 0 <= t[2] and -0.01 <= t[1] and t[2] <= 0.01
         else "구분 능력이 바뀜" if not t[1] <= 0 <= t[2] else "결론 불가")
    out += ["", f"**주 판정** ΔAUC(축소 − CE) = {fmt(t)} → {v}",
            f"보조 ΔAUC(축소 − 가중 CE) = {fmt(ci(P, D, N, {'auc_undersample': 1, 'auc_weighted': -1}))}"]
    out += [f"보조 Δ{m}(축소 − CE) = {fmt(ci(P, D, N, {f'{m}_undersample': 1, f'{m}_ce': -1}))}" for m in ("tpr", "tnr", "f1a")]
    return out


def vs_ce(method, depths, refs=()):
    """E9-E12: method vs CE (and optional extra reference losses) per depth, pre-registered AUC rule."""
    R = {(d, l): load(d, l) for d in depths for l in ("ce", method, *refs)}
    conds = {}
    for (d, l), rs in R.items():
        for k, m in (("auc", auc_at("e_auc")), ("tpr", rate("e_a", 1)), ("tnr", rate("e_a", 0)), ("f1a", f1_a), ("f1b", f1_b),
                     ("vf1a", lambda r, i: r["vf1"][r["e_a"]])):
            conds[f"{k}_{d}_{l}"] = (f"{d}{l}", rs, m)
    P, D, N = boot(conds)
    out = [f"### {method}: 조건별 (테스트, seed 5개 평균)", "",
           "| 조건 | e_AUC | AUC@e_AUC | TPR@A | TNR@A | F1@A | F1@B | 검증 F1@A |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for d, l in R:
        out.append(f"| {d}층 {l} | {' / '.join(str(r['e_auc'] + 1) for r in R[d, l])} | " + " | ".join(
            f"{P[f'{k}_{d}_{l}']:.4f}" for k in ("auc", "tpr", "tnr", "f1a", "f1b", "vf1a")) + " |")
    out += ["", "| 비교 | ΔAUC [95% CI] | 판정 | ΔTPR@A | ΔTNR@A | ΔF1@A | ΔF1@B |", "|---|---|---|---|---|---|---|"]
    for d in depths:
        for ref in ("ce", *refs):
            t = ci(P, D, N, {f"auc_{d}_{method}": 1, f"auc_{d}_{ref}": -1})
            v = ("구분 능력은 바뀌지 않음" if t[1] <= 0 <= t[2] and -0.01 <= t[1] and t[2] <= 0.01
                 else "구분 능력이 바뀜" if not t[1] <= 0 <= t[2] else "결론 불가") if ref == "ce" else "(보조)"
            sub = [fmt(ci(P, D, N, {f"{k}_{d}_{method}": 1, f"{k}_{d}_{ref}": -1})) for k in ("tpr", "tnr", "f1a", "f1b")]
            out.append(f"| {d}층 {method} − {ref} | {fmt(t)} | {v} | " + " | ".join(sub) + " |")
    return out, R, P, D, N


def e9():
    return vs_ce("focal", (1, 12))[0]


def e10():
    out, R, *_ = vs_ce("ce3", (1, 12))
    out += ["", "### 3분류 혼동행렬 (테스트, 규칙 A epoch, argmax, seed 5개 평균 비율)", "",
            "| 층 | 실제 | → none | → offensive | → hate |", "|---|---|---:|---:|---:|"]
    lab = three_way_test()
    for d in (1, 12):
        M = np.zeros((3, 3))
        for r in R[d, "ce3"]:
            pred = np.load(HERE / "runs" / f"l{d}_ce3_e30_s{r['seed']}.npz")["test_logits"][r["e_a"]].argmax(1)
            for i in range(3):
                M[i] += np.bincount(pred[lab == i], minlength=3) / (lab == i).sum() / 5
        out += [f"| {d} | {n} | " + " | ".join(f"{x:.3f}" for x in M[i]) + " |" for i, n in enumerate(("none", "offensive", "hate"))]
        miss = M[2, :2]
        out.append(f"| {d} | 놓친 hate 중 offensive 비율 | | {miss[1] / miss.sum():.3f} | |")
    return out


def three_way_test():
    orig = {r["comments"]: r["hate"] for sp in ("train", "dev") for r in csv.DictReader(
        open(ROOT / f"korean-hate-speech/labeled/{sp}.tsv", encoding="utf-8-sig"), delimiter="\t")}
    rows = csv.DictReader(open(ROOT / "korean-hate-speech/preprocessed/test.tsv", encoding="utf-8-sig"), delimiter="\t")
    return np.array([{"none": 0, "offensive": 1, "hate": 2}[orig[r["comments"]]] for r in rows])


def e11():
    out, R, P, D, N = vs_ce("aeda", (12,))
    t = ci(P, D, N, {"vf1a_12_aeda": 1, "vf1a_12_ce": -1})
    out += ["", f"**원본 질문 (C1):** 검증 Macro F1@A (AEDA − CE) = {fmt(t)} → "
            f"{'AEDA 효과 있음' if not t[1] <= 0 <= t[2] else '효과 확인 안 됨'} (원본 seed 42: AEDA − 기본 = −0.0124)"]
    return out


def e12():
    return vs_ce("undersample_none", (1,), refs=("undersample",))[0]


def sub(r, i, rows=None):
    """Local test positions of run r for a full-test-row sample i (slice = all), optionally limited to full rows `rows`."""
    full = r["it"] if isinstance(i, slice) else i
    loc = np.full(837, -1); loc[r["it"]] = np.arange(len(r["it"]))
    L = loc[full]; L = L[L >= 0]
    return L if rows is None else L[rows[r["it"][L]]]


def e13():
    lab = three_way_test()
    pairs = {"pair_ho": "hate–offensive", "pair_hn": "hate–none", "pair_on": "offensive–none"}
    R = {(d, l): load(d, l) for d in (1, 12) for l in pairs}
    m = lambda r, i: roc_auc_score(r["yt"][sub(r, i)], r["T"][r["e_auc"]][sub(r, i)])
    P, D, N = boot({f"{l}_{d}": (f"{d}{l}", R[d, l], m) for d, l in R}, n=837)
    out = ["### E13 경계별 전용 2분류 모델 (테스트 AUC@e_AUC, seed 5개 평균)", "",
           "| 경계 | 학습 수 | 1층 | 12층 | 12층 − 1층 |", "|---|---:|---:|---:|---|"]
    ntr = {"pair_ho": 3777, "pair_hn": 4522, "pair_on": 5087}
    for l, nm in pairs.items():
        out.append(f"| {nm} | {ntr[l]} | {P[f'{l}_1']:.4f} | {P[f'{l}_12']:.4f} | {fmt(ci(P, D, N, {f'{l}_12': 1, f'{l}_1': -1}))} |")
    out += ["", "| 층 | 비교 | ΔAUC [95% CI] | 판정 |", "|---|---|---|---|"]
    for d in (1, 12):
        for other in ("pair_hn", "pair_on"):
            t = ci(P, D, N, {f"{other}_{d}": 1, f"pair_ho_{d}": -1})
            v = (f"hate–offensive가 {pairs[other]}보다 어렵다" if t[1] > 0 else
                 f"hate–offensive가 {pairs[other]}보다 쉽다" if t[2] < 0 else "구분 불가")
            out.append(f"| {d} | {pairs[other]} − hate–offensive | {fmt(t)} | {v} |")
    # reference (exploratory): pairwise AUC inside the existing full-data models
    out += ["", "### 참고 (탐색적): 전체 데이터로 학습한 모델 점수의 쌍별 AUC (테스트, e_AUC)", "",
            "| 모델 | hate–offensive | hate–none | offensive–none |", "|---|---:|---:|---:|"]
    for d, l in [(1, "ce"), (12, "ce"), (1, "ce3"), (12, "ce3")]:
        try:
            rs = load(d, l)
        except FileNotFoundError:
            continue
        cells = []
        for a_, b_ in ((2, 1), (2, 0), (1, 0)):
            rows = (lab == a_) | (lab == b_)
            cells.append(np.mean([roc_auc_score(lab[rows] == a_, r["T"][r["e_auc"]][rows]) for r in rs]))
        out.append(f"| {d}층 {l} | " + " | ".join(f"{c:.4f}" for c in cells) + " |")
    return out


def title_prior():
    """Per-article hate rate in train (Laplace-smoothed), for each test row; and the same for val rows."""
    src = {}
    for sp in ("train", "dev"):
        rows = list(csv.DictReader(open(ROOT / f"korean-hate-speech/labeled/{sp}.tsv", encoding="utf-8-sig"), delimiter="\t"))
        titles = (ROOT / f"korean-hate-speech/news_title/{sp}.news_title.txt").read_text(encoding="utf-8").splitlines()
        src.update({r["comments"]: t.strip('"') for r, t in zip(rows, titles)})
    rd = lambda sp: list(csv.DictReader(open(ROOT / f"korean-hate-speech/preprocessed/{sp}.tsv", encoding="utf-8-sig"), delimiter="\t"))
    h, n = {}, {}
    for r in rd("train"):
        t = src[r["comments"]]; n[t] = n.get(t, 0) + 1; h[t] = h.get(t, 0) + (r["hate"] == "True")
    base = sum(h.values()) / sum(n.values())
    f = lambda sp: np.array([(h.get(src[r["comments"]], 0) + base) / (n.get(src[r["comments"]], 0) + 1) for r in rd(sp)])
    return f("validation"), f("test")


def e14():
    out, R, P, D, N = vs_ce("title", (12,))
    lab = three_way_test(); ho = lab > 0
    m = lambda r, i: (lambda L: roc_auc_score(lab[L] == 2, r["T"][r["e_auc"]][L]))(
        np.arange(837)[ho] if isinstance(i, slice) else i[ho[i]])
    P2, D2, N2 = boot({f"ho_{l}": (l, R[12, l], m) for l in ("ce", "title")})
    t = ci(P2, D2, N2, {"ho_title": 1, "ho_ce": -1})
    out += ["", f"**보조 (경계):** hate–offensive AUC (테스트 hate+offensive 470개, e_AUC) CE {P2['ho_ce']:.4f} → 제목 {P2['ho_title']:.4f}, "
            f"Δ = {fmt(t)} → {'맥락이 이 경계 구분을 높인다' if t[1] > 0 else '향상 확인 안 됨'}"]
    pv, pt = title_prior()
    yt = R[12, "ce"][0]["yt"]
    out.append(f"\n**기사 사전확률 기준선:** 학습셋 기사별 혐오 비율만으로 낸 테스트 AUC = {roc_auc_score(yt, pt):.4f}")
    from sklearn.linear_model import LogisticRegression
    comb = []
    for r in R[12, "ce"]:
        e = r["e_auc"]; lg = lambda q: np.log(q / (1 - q))
        clf = LogisticRegression().fit(np.c_[r["V"][e], lg(pv)], r["yv"])
        comb.append(roc_auc_score(yt, clf.decision_function(np.c_[r["T"][e], lg(pt)])))
    out.append(f"**CE 점수 + 기사 사전확률 (검증셋으로 결합):** 테스트 AUC = {np.mean(comb):.4f} (seed 5개 평균). "
               f"제목 모델이 이 값을 넘지 못하면 향상은 기사 단위 암기로 설명될 수 있다.")
    return out


def selftest():
    rng = np.random.default_rng(1)
    for _ in range(200):
        y = rng.integers(0, 2, 60); s = np.round(rng.normal(size=60), 1)  # rounding creates ties
        t, f = best_threshold(y, s)
        brute = max(macro_f1(y, (s >= u).astype(int)) for u in np.unique(s))
        assert abs(f - brute) < 1e-12 and abs(macro_f1(y, (s >= t).astype(int)) - f) < 1e-12
    return ["selftest ok"]


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "selftest":
        print(selftest()[0]); sys.exit()
    lines = {"e3": e3, "e4": e4, "e5": e5, "e7": e7, "e8": e8, "e9": e9, "e10": e10, "e11": e11, "e12": e12, "e13": e13, "e14": e14}[part]()
    (HERE / f"{part}_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
