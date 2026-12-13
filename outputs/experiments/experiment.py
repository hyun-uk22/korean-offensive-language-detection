"""One training run that records val/test log-odds after every epoch (no checkpoints saved).

Run from repo root:
  .venv/Scripts/python outputs/experiments/experiment.py --layers 1 --loss ce --seed 42
Skips the run if its result file already exists, so a killed batch can be resumed.
Optimizer/schedule match train.py (Trainer defaults, lr 2e-5, wd 0.01, no warmup, linear decay).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from train import load_records, tokenize_records  # noqa: E402
from train_topdrop import prune_top_layers  # noqa: E402

DATA = ROOT / "korean-hate-speech" / "preprocessed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, choices=[1, 12], required=True)
    ap.add_argument("--loss", choices=["ce", "weighted", "oversample", "undersample", "focal", "ce3", "undersample_none", "aeda",
                             "pair_ho", "pair_hn", "pair_on", "title", "toxic"],
                    required=True,
                    help="oversample/undersample = plain CE on a train set with True rows duplicated / False rows dropped to 1:1; focal = focal loss gamma 2, no alpha; ce3 = 3-class (none/offensive/hate) CE, scored hate vs rest; undersample_none = drop none rows to the hate count, keep offensive; aeda = original AEDA (1 fresh variant per row per epoch); pair_ho/pair_hn/pair_on = binary hate-vs-offensive / hate-vs-none / offensive-vs-none on those rows only (all splits); title = comment + news title as a sentence pair; toxic = binary hate+offensive (True) vs none (False) on all rows")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    a = ap.parse_args()
    name = f"l{a.layers}_{a.loss}_e{a.epochs}_s{a.seed}"
    out = a.out_dir / f"{name}.npz"
    if out.exists():
        print(f"skip {name}: exists"); return

    import numpy as np
    import torch
    import transformers
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)

    train, val, test = (load_records(DATA / f"{s}.tsv") for s in ("train", "validation", "test"))
    n_original = len(train)
    idx = {"val": np.arange(len(val)), "test": np.arange(len(test))}  # rows of the full split that were used
    if a.loss in ("ce3", "undersample_none", "toxic") or a.loss.startswith("pair_"):  # original 3-way label (none/offensive/hate)
        import csv
        orig = {r["comments"]: r["hate"] for sp in ("train", "dev") for r in csv.DictReader(
            open(ROOT / f"korean-hate-speech/labeled/{sp}.tsv", encoding="utf-8-sig"), delimiter="\t")}
    if a.loss in ("ce3", "undersample_none"):
        three = [orig[r["text"]] for r in train]
        assert all((t == "hate") == (r["labels"] == 1) for t, r in zip(three, train))
        if a.loss == "ce3":
            train = [{**r, "labels": {"none": 0, "offensive": 1, "hate": 2}[t]} for r, t in zip(train, three)]
    if a.loss.startswith("pair_"):
        neg, pos = {"pair_ho": ("offensive", "hate"), "pair_hn": ("none", "hate"), "pair_on": ("none", "offensive")}[a.loss]
        def pair(recs):
            keep = [i for i, r in enumerate(recs) if orig[r["text"]] in (neg, pos)]
            return [{**recs[i], "labels": int(orig[recs[i]["text"]] == pos)} for i in keep], np.array(keep)
        train, _ = pair(train); val, idx["val"] = pair(val); test, idx["test"] = pair(test)
    if a.loss == "toxic":
        train, val, test = ([{**r, "labels": int(orig[r["text"]] != "none")} for r in recs] for recs in (train, val, test))
    if a.loss == "title":
        import csv
        src = {}
        for sp in ("train", "dev"):
            rows = list(csv.DictReader(open(ROOT / f"korean-hate-speech/labeled/{sp}.tsv", encoding="utf-8-sig"), delimiter="\t"))
            titles = (ROOT / f"korean-hate-speech/news_title/{sp}.news_title.txt").read_text(encoding="utf-8").splitlines()
            assert len(rows) == len(titles), sp
            src.update({r["comments"]: t.strip('"') for r, t in zip(rows, titles)})
        train, val, test = ([{**r, "title": src[r["text"]]} for r in recs] for recs in (train, val, test))
    if a.loss == "oversample":
        import random
        pos = [r for r in train if r["labels"] == 1]
        k, rem = divmod(len(train) - 2 * len(pos), len(pos))  # extra copies so True count == False count
        train = train + pos * k + random.Random(a.seed).sample(pos, rem)
    elif a.loss == "undersample":
        import random
        pos = [r for r in train if r["labels"] == 1]
        train = pos + random.Random(a.seed).sample([r for r in train if r["labels"] == 0], len(pos))
    elif a.loss == "undersample_none":
        import random
        none = [r for r, t in zip(train, three) if t == "none"]
        keep = random.Random(a.seed).sample(none, sum(r["labels"] for r in train))
        train = [r for r, t in zip(train, three) if t != "none"] + keep
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained("klue/roberta-base")
    names = ["none", "offensive", "hate"] if a.loss == "ce3" else ["False", "True"]
    model = AutoModelForSequenceClassification.from_pretrained(
        "klue/roberta-base", num_labels=len(names), id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)})
    if a.layers < 12:
        prune_top_layers(model, 12 - a.layers)
    collate = DataCollatorWithPadding(tok)
    if a.loss == "title":  # comment first, title truncated if the pair exceeds 128 tokens (comments are <= 82)
        from datasets import Dataset
        enc = lambda recs: Dataset.from_list(recs).map(
            lambda b: tok(b["text"], b["title"], truncation="only_second", max_length=128,
                          return_token_type_ids=False), batched=True,  # RoBERTa has 1 segment type
            remove_columns=["text", "title"])
        ds = {k: enc(v) for k, v in (("train", train), ("val", val), ("test", test))}
    else:
        ds = {k: tokenize_records(v, tok, 128) for k, v in (("train", train), ("val", val), ("test", test))}

    n_pos = sum(r["labels"] == len(names) - 1 for r in train)
    # balanced weights n / (2 * n_c): same expected gradient as 1:1 resampling, same step count
    weight = torch.tensor([len(train) / (2 * (len(train) - n_pos)), len(train) / (2 * n_pos)])

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            if a.loss == "focal":
                ce = torch.nn.functional.cross_entropy(outputs.logits.float(), labels, reduction="none")
                loss = ((1 - torch.exp(-ce)) ** 2 * ce).mean()
            else:
                loss = torch.nn.functional.cross_entropy(outputs.logits.float(), labels,
                                                         weight=weight.to(outputs.logits.device))
            return (loss, outputs) if return_outputs else loss

    @torch.no_grad()
    def logodds(dataset):
        model.eval()
        res, raw = [], []
        for i in range(0, len(dataset), 64):
            batch = collate([dataset[j] for j in range(i, min(i + 64, len(dataset)))])
            batch = {k: v.to(model.device) for k, v in batch.items() if k != "labels"}
            lg = model(**batch).logits.float()
            # 3-class: hate log-odds vs (none or offensive)
            res.append((lg[:, -1] - torch.logsumexp(lg[:, :-1], dim=1)).cpu().numpy()); raw.append(lg.cpu().numpy())
        model.train()
        return np.concatenate(res), np.concatenate(raw)

    rec = {"val": [], "test": [], "val_logits": [], "test_logits": [], "train_sec": [], "eval_sec": []}

    class Record(TrainerCallback):
        def on_epoch_begin(self, *args, **kw):
            torch.cuda.synchronize(); self.t = time.perf_counter()

        def on_epoch_end(self, *args, **kw):
            torch.cuda.synchronize(); t1 = time.perf_counter()
            rec["train_sec"].append(t1 - self.t)
            for k in ("val", "test"):
                score, raw = logodds(ds[k]); rec[k].append(score); rec[f"{k}_logits"].append(raw)
            rec["eval_sec"].append(time.perf_counter() - t1)

    torch.cuda.reset_peak_memory_stats()
    callbacks, train_ds = [Record()], ds["train"]
    if a.loss == "aeda":
        from train import AedaEpochCallback
        from training_data import AedaEpochDataset
        train_ds = AedaEpochDataset(train, ds["train"], tok, 128, seed=a.seed, num_aug=1, punctuation_ratio=0.3,
                                    excluded_texts=(r["text"] for r in val))
        callbacks.insert(0, AedaEpochCallback(train_ds))
    trainer = (WeightedTrainer if a.loss in ("weighted", "focal") else Trainer)(
        model=model, train_dataset=train_ds, processing_class=tok, data_collator=collate,
        callbacks=callbacks,
        args=TrainingArguments(
            output_dir=str(a.out_dir / "tmp" / name), learning_rate=2e-5, per_device_train_batch_size=32,
            num_train_epochs=a.epochs, weight_decay=0.01, eval_strategy="no", save_strategy="no",
            logging_strategy="epoch", report_to="none", seed=a.seed, dataloader_num_workers=0))
    trainer.train()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {**{k: str(v) for k, v in vars(a).items()}, "n_train": len(train_ds), "n_train_original": n_original, "n_pos": n_pos,
            "class_weight": weight.tolist() if a.loss == "weighted" else None,
            "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0)}
    np.savez_compressed(out, val=np.stack(rec["val"]), test=np.stack(rec["test"]),
                        val_logits=np.stack(rec["val_logits"]), test_logits=np.stack(rec["test_logits"]),
                        idx_val=idx["val"], idx_test=idx["test"],
                        y_val=np.array([r["labels"] for r in val]), y_test=np.array([r["labels"] for r in test]),
                        train_sec=np.array(rec["train_sec"]), eval_sec=np.array(rec["eval_sec"]),
                        meta=json.dumps(meta))
    print(f"saved {out}  train {sum(rec['train_sec']):.0f}s  peak {meta['peak_gpu_mb']:.0f}MB")


if __name__ == "__main__":
    main()
