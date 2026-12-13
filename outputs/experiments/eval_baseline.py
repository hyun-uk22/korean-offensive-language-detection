"""Score the original-code baseline models (train.py / train_topdrop.py, 50 epochs, best val Macro F1 kept) on val/test.

Run from repo root: HF_HUB_OFFLINE=1 .venv/Scripts/python outputs/experiments/eval_baseline.py
Writes runs/l{1,12}_orig_s{seed}.npz with val/test log-odds (shape [1, n]) so analyze_prf.py can treat each as a
one-epoch run (rule A = the saved model). Check: recomputed val Macro F1 must match the run's validation_metrics.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from train import load_records, tokenize_records  # noqa: E402
from analyze_rest import macro_f1  # noqa: E402

DATA = ROOT / "korean-hate-speech" / "preprocessed"
MODELS = {(d, 42): ROOT / "outputs" / "ratio_study" / f"l{d}_natural" for d in (1, 12)}
MODELS.update({(d, s): ROOT / "outputs" / "baseline_original" / f"l{d}_s{s}" for d in (1, 12) for s in (43, 44, 45, 46)})


@torch.no_grad()
def logodds(model, tok, records, dev):
    ds = tokenize_records(records, tok, 128)
    out = []
    for i in range(0, len(ds), 64):
        b = tok.pad([{k: ds[j][k] for k in ("input_ids", "attention_mask")} for j in range(i, min(i + 64, len(ds)))],
                    return_tensors="pt").to(dev)
        lg = model(**b).logits.float()
        out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out)


def main():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    val, test = load_records(DATA / "validation.tsv"), load_records(DATA / "test.tsv")
    yv, yt = (np.array([r["labels"] for r in x]) for x in (val, test))
    for (d, s), path in MODELS.items():
        out = HERE / "runs" / f"l{d}_orig_s{s}.npz"
        if out.exists() or not (path / "model.safetensors").exists():
            print("skip", out.name, "(exists)" if out.exists() else "(model missing)"); continue
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(dev).eval()
        V, T = logodds(model, tok, val, dev), logodds(model, tok, test, dev)
        saved = json.loads((path / "validation_metrics.json").read_text(encoding="utf-8"))["eval_macro_f1"]
        mine = macro_f1(yv, (V >= 0).astype(int))
        assert abs(mine - saved) < 2e-3, f"{path}: val Macro F1 {mine:.5f} != saved {saved:.5f}"
        np.savez(out, val=V[None], test=T[None], y_val=yv, y_test=yt, train_sec=np.zeros(1))
        print(f"{out.name}: val F1 {mine:.5f} (saved {saved:.5f}), test F1 {macro_f1(yt, (T >= 0).astype(int)):.5f}")


if __name__ == "__main__":
    main()
