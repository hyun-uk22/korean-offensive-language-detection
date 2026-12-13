"""Export the classifier to int8 ONNX for the in-browser extension (onnx version), then check it.

Run from repo root:  .venv/Scripts/python extension/export_onnx.py
Writes extension/onnx/models/hate/{config.json, tokenizer.json, tokenizer_config.json, onnx/model_quantized.onnx}
(the layout transformers.js reads) and asserts the int8 model's test AUC is within 0.005 of PyTorch's.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import roc_auc_score as auc
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "outputs" / "extension_model" / "l12_e2"  # train.py --epochs 2 (12 layers, seed 42)
OUT = Path(__file__).resolve().parent / "onnx" / "models" / "hate"


@torch.no_grad()
def score(tok, model, texts, batch=64):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], truncation=True, max_length=128, padding=True,
                  return_token_type_ids=False, return_tensors="pt").to(model.device)
        out += model(**enc).logits.float().softmax(-1)[:, 1].tolist()
    return out


def test_set():
    from train import load_records
    recs = load_records(ROOT / "korean-hate-speech" / "preprocessed" / "test.tsv")
    return [r["text"] for r in recs], [r["labels"] for r in recs]


def main():
    (OUT / "onnx").mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    fp32, q8 = OUT / "onnx" / "model.onnx", OUT / "onnx" / "model_quantized.onnx"

    class Logits(torch.nn.Module):  # plain tensor in/out for the exporter
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    enc = tok(["예시 문장"], return_tensors="pt", return_token_type_ids=False)
    torch.onnx.export(Logits(model), (enc["input_ids"], enc["attention_mask"]), str(fp32), dynamo=False,
                      input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    "logits": {0: "batch"}})
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(fp32), str(q8), weight_type=QuantType.QInt8, per_channel=True)
    fp32.unlink()  # only the int8 model ships

    shutil.copy(MODEL / "config.json", OUT / "config.json")
    shutil.copy(MODEL / "tokenizer.json", OUT / "tokenizer.json")
    cfg = json.loads((MODEL / "tokenizer_config.json").read_text(encoding="utf-8"))
    cfg["model_max_length"] = 128  # same truncation as training
    (OUT / "tokenizer_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # check: int8 ONNX vs PyTorch fp32 on the test set
    import onnxruntime as ort
    sess = ort.InferenceSession(str(q8), providers=["CPUExecutionProvider"])
    texts, y = test_set()
    p_onnx = []
    for i in range(0, len(texts), 64):
        e = tok(texts[i:i + 64], truncation=True, max_length=128, padding=True, return_token_type_ids=False,
                return_tensors="np")
        lg = sess.run(None, {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]})[0]
        p_onnx += (np.exp(lg) / np.exp(lg).sum(1, keepdims=True))[:, 1].tolist()
    p_torch = score(tok, model.eval(), texts)  # the exporter leaves the model in train mode
    a_t, a_o = auc(y, p_torch), auc(y, p_onnx)
    print(f"size {q8.stat().st_size / 2**20:.0f} MB | test AUC torch {a_t:.4f} onnx-int8 {a_o:.4f} | "
          f"max |dp| {np.abs(np.array(p_torch) - p_onnx).max():.3f}")
    assert abs(a_t - a_o) <= 0.005, (a_t, a_o)
    print("export OK")


if __name__ == "__main__":
    main()
