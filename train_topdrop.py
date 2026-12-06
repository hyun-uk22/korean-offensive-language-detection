"""Train after removing top layers or selected original RoBERTa Encoder layers.

Usage: python train_topdrop.py --drop-count 4 --epochs 50
Selected layers: python train_topdrop.py --drop-layers 3 6 --epochs 50
Random weights: python train_topdrop.py --init-mode random --drop-count 0
Pretrained embeddings only: python train_topdrop.py --init-mode embeddings-only --drop-count 11
Pretrained Encoder only: python train_topdrop.py --init-mode encoder-only --drop-count 11
--drop-count accepts 0..11 (default: 0), keeping at least one Encoder.
Training defaults match train.py: maximum 50 epochs, seed=42 and AEDA off.
The source model, existing training scripts, and previous outputs are preserved.
"""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time

from early_stopping import (MinEpochEarlyStoppingCallback, add_early_stopping_arguments,
                            validate_early_stopping_arguments)
from train import (AedaEpochCallback, DEFAULT_DATA, EpochMetricsCallback, ROOT,
                   compute_metrics, load_records, save_json, tokenize_records)
from training_report import (TrainingTimingCallback, best_checkpoint_epoch,
                             format_duration, synchronize_device, write_training_report)


def retained_original_layers(drop_count):
    """Original layer numbers kept after top-down deletion, always at least one."""
    if isinstance(drop_count, bool) or not isinstance(drop_count, int) or not 0 <= drop_count <= 11:
        raise ValueError("drop_count must be an integer in 0..11; at least one Encoder must remain")
    return list(range(1, 13 - drop_count))


def normalize_drop_layers(drop_layers):
    """Validate original 1-based layer numbers, preserving at least one layer."""
    if not isinstance(drop_layers, (list, tuple)):
        raise ValueError("drop_layers must be a list of original layer numbers in 1..12")
    if any(isinstance(layer, bool) or not isinstance(layer, int) or not 1 <= layer <= 12
           for layer in drop_layers):
        raise ValueError("Every layer number must be an integer in 1..12 (original 1-based numbering)")
    if len(set(drop_layers)) != len(drop_layers):
        raise ValueError("Duplicate layer numbers are not allowed")
    if len(drop_layers) == 12:
        raise ValueError("At least one Encoder layer must remain")
    return sorted(drop_layers)


def resolve_layer_selection(drop_count=0, drop_layers=None):
    if drop_layers is None:
        retained = retained_original_layers(drop_count)
        return {"strategy": "top", "drop_count": drop_count,
                "removed_layers": list(range(len(retained) + 1, 13)), "run_tag": f"topdrop_{drop_count:02d}"}
    if drop_count != 0:
        raise ValueError("Use --drop-count or --drop-layers, not both")
    if not drop_layers:
        raise ValueError("--drop-layers requires at least one layer number")
    removed = normalize_drop_layers(drop_layers)
    return {"strategy": "specified", "drop_count": len(removed), "removed_layers": removed,
            "run_tag": "drop_layers_" + "_".join(f"{number:02d}" for number in removed)}


def prune_layers(model, drop_layers, *, strategy="specified"):
    """Remove selected modules and retain the exact remaining weights."""
    import torch

    removed = normalize_drop_layers(drop_layers)
    retained = [number for number in range(1, 13) if number not in removed]
    if model.config.model_type != "roberta":
        raise ValueError("This experiment requires a RoBERTa sequence classifier")
    layers = model.roberta.encoder.layer
    if len(layers) != 12 or model.config.num_hidden_layers != 12:
        raise ValueError("Every experiment must start with the original 12-layer source model")
    if getattr(model.config, "layer_pruning", None):
        raise ValueError("Source model already has pruning metadata; start from the original checkpoint")
    parameters_before = sum(parameter.numel() for parameter in model.parameters())
    model.roberta.encoder.layer = torch.nn.ModuleList([layers[number - 1] for number in retained])
    model.config.num_hidden_layers = len(retained)
    for index, layer in enumerate(model.roberta.encoder.layer):
        layer.attention.self.layer_idx = index
    metadata = {
        "strategy": strategy,
        "drop_count": len(removed),
        "original_num_hidden_layers": 12,
        "num_hidden_layers": len(retained),
        "removed_original_layers_1based": removed,
        "retained_original_layers_1based": retained,
        "parameters_before": parameters_before,
        "parameters_after": sum(parameter.numel() for parameter in model.parameters()),
    }
    model.config.layer_pruning = metadata
    return metadata


def prune_top_layers(model, drop_count):
    """Backward-compatible top-down removal using the common pruning function."""
    retained = retained_original_layers(drop_count)
    return prune_layers(model, list(range(len(retained) + 1, 13)), strategy="top")


def validate_output_paths(model_dir, output_dir, source_dir=None):
    """Prevent input-model overwrite, output reuse, or overlapping save folders."""
    destinations = [Path(model_dir).resolve(), Path(output_dir).resolve()]
    if any(a == b or a in b.parents or b in a.parents
           for a, b in [(destinations[0], destinations[1])]):
        raise ValueError("--model-dir and --output-dir must be separate, non-overlapping folders")
    for path in destinations:
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError(f"Output folder must be new or empty to preserve existing files: {path}")
        if source_dir is not None:
            source = Path(source_dir).resolve()
            if path == source or path in source.parents or source in path.parents:
                raise ValueError(f"Output must not overlap the source model folder: {source}")


def initialize_binary_model(model_name, init_mode, seed, *, local_files_only=False):
    """Choose starting weights; keep matching random components identical by seed.

    Construct all 12 layers before pruning so the initialization does not depend
    on the requested depth. Loading source weights must not consume the training RNG.
    """
    import copy
    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, set_seed

    if init_mode not in ("pretrained", "random", "embeddings-only", "encoder-only"):
        raise ValueError(f"Unknown initialization mode: {init_mode}")
    labels = dict(num_labels=2, id2label={0: "False", 1: "True"}, label2id={"False": 0, "True": 1})
    set_seed(seed)
    if init_mode == "pretrained":
        # Preserve the original behavior, including local fine-tuned heads.
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, local_files_only=local_files_only, **labels)
        components = {"embeddings": "source_checkpoint", "encoder": "source_checkpoint",
                      "classifier": "source_checkpoint_or_random_if_missing"}
    else:
        config = AutoConfig.from_pretrained(model_name, local_files_only=local_files_only, **labels)
        if config.model_type != "roberta" or config.num_hidden_layers != 12:
            raise ValueError("Initialization experiments require an original 12-layer RoBERTa config")
        if getattr(config, "layer_pruning", None):
            raise ValueError("Source config already has pruning metadata; use the original checkpoint")
        model = AutoModelForSequenceClassification.from_config(config)
        components = {"embeddings": "random", "encoder": "random", "classifier": "random"}
        if init_mode in ("embeddings-only", "encoder-only"):
            # Embeddings include token/position/type tables and their LayerNorm;
            # Encoder includes attention, FFN and Encoder LayerNorm in all layers.
            # Load on CPU and restore its RNG state, avoiding changes to the paired
            # random model or later training. Copy tensors, never share source modules.
            with torch.random.fork_rng(devices=[]):
                backbone = AutoModel.from_pretrained(
                    model_name, config=copy.deepcopy(config), local_files_only=local_files_only,
                    add_pooling_layer=False)
                component = "embeddings" if init_mode == "embeddings-only" else "encoder"
                getattr(model.roberta, component).load_state_dict(
                    getattr(backbone, component).state_dict(), strict=True)
                del backbone
            components[component] = "source_checkpoint"
    info = {
        "mode": init_mode, "source": str(model_name), "seed": seed,
        "components": components, "tokenizer": "source_checkpoint",
        "all_parameters_trainable": all(parameter.requires_grad for parameter in model.parameters()),
        "initialization_order": "initialize_12_layers_then_prune",
        "random_initialization": "RoBERTa defaults: normal matrices, zero biases, LayerNorm weight=1",
    }
    model.config.weight_initialization = info
    return model, info


def build_parser(drop_count=None, *, initialization_options=True):
    if drop_count is not None:
        retained_original_layers(drop_count)
    parser = argparse.ArgumentParser(description=(
        "Remove top Encoder layers or select original layer numbers, retaining at least one. "
        "Defaults match train.py; pretrained weights are used unless --init-mode changes them."))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--drop-count", type=int, choices=range(12),
                        default=0 if drop_count is None else drop_count,
                        help="Number of last Encoder layers to remove (default: 0; keep all 12)")
    selection.add_argument("--drop-layers", type=int, nargs="+", choices=range(1, 13), metavar="LAYER",
                           help="Original 1-based layer numbers to remove, e.g. --drop-layers 6 or --drop-layers 3 6")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-name", default="klue/roberta-base",
                        help="Original 12-layer pretrained model ID or fine-tuned local model folder")
    if initialization_options:
        parser.add_argument("--init-mode", choices=("pretrained", "random", "embeddings-only", "encoder-only"),
                            default="pretrained", help=(
                                "Starting weights: pretrained (original behavior), random (all new weights), "
                                "embeddings-only (source embeddings with random Encoder and classifier), "
                                "encoder-only (source Encoder with random embeddings and classifier). "
                                "All parameters remain trainable; tokenizer is unchanged."))
    parser.add_argument("--output-dir", type=Path,
                        help="Checkpoint folder (default: outputs/<selection>_<timestamp>)")
    parser.add_argument("--model-dir", type=Path,
                        help="Final model folder (default: models/<selection>_<timestamp>)")
    parser.add_argument("--epochs", type=float, default=50, help="Maximum training epochs (default: 50)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--train-eval", action=argparse.BooleanOptionalAction, default=False,
                        help="Re-evaluate the full training set each epoch (default: off; --train-eval enables it)")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--aeda", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--aeda-num-aug", type=int, default=1)
    parser.add_argument("--aeda-punctuation-ratio", type=float, default=0.3)
    parser.add_argument("--wandb-project", default="hate-speech-detection")
    parser.add_argument("--wandb-run-name", help="Run name (default: <selection>_<timestamp>)")
    parser.add_argument("--no-wandb", action="store_true")
    add_early_stopping_arguments(parser)
    return parser


def main(drop_count=None, argv=None):
    parser = build_parser(drop_count)
    args = parser.parse_args(argv)
    validate_early_stopping_arguments(parser, args)
    if drop_count is not None and (args.drop_count != drop_count or args.drop_layers is not None):
        parser.error("This compatibility entry point fixes --drop-count to " + str(drop_count))
    try:
        selection = resolve_layer_selection(args.drop_count, args.drop_layers)
    except ValueError as error:
        parser.error(str(error))
    args.drop_count = selection["drop_count"]
    if args.drop_layers is not None:
        args.drop_layers = selection["removed_layers"]
    init_prefix = "" if args.init_mode == "pretrained" else args.init_mode.replace("-", "_") + "_"
    run_name = init_prefix + selection["run_tag"] + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.output_dir is None:
        args.output_dir = ROOT / "outputs" / run_name
    if args.model_dir is None:
        args.model_dir = ROOT / "models" / run_name
    if args.wandb_run_name is None:
        args.wandb_run_name = run_name
    args.drop_strategy = selection["strategy"]
    for name in ("epochs", "batch_size", "eval_batch_size", "learning_rate", "max_length"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{name.replace('_', '-')} must be positive and finite")
    if args.aeda_num_aug < 1:
        parser.error("--aeda-num-aug must be positive")
    if not math.isfinite(args.aeda_punctuation_ratio) or not 0 < args.aeda_punctuation_ratio <= 1:
        parser.error("--aeda-punctuation-ratio must be in (0, 1]")
    local_source = Path(args.model_name)
    source_dir = local_source if local_source.is_dir() else None
    try:
        validate_output_paths(args.model_dir, args.output_dir, source_dir)
    except ValueError as error:
        parser.error(str(error))
    train = load_records(args.data_dir / "train.tsv")
    validation = load_records(args.data_dir / "validation.tsv")
    if {row["labels"] for row in train} != {0, 1}:
        parser.error("Train must contain both False and True labels")
    print(f"Source: {args.model_name} | Strategy: {args.drop_strategy} | "
          f"Remove original layers {selection['removed_layers']} | 12 -> {12 - args.drop_count} layers", flush=True)
    print(f"Final model: {args.model_dir.resolve()}\nCheckpoints: {args.output_dir.resolve()}", flush=True)
    print(f"Full training-set evaluation each epoch: {'on' if args.train_eval else 'off'}", flush=True)

    import torch
    from transformers import (AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=source_dir is not None)
    if args.max_length > tokenizer.model_max_length:
        parser.error("--max-length exceeds the tokenizer context limit")
    try:
        model, weight_initialization = initialize_binary_model(
            args.model_name, args.init_mode, args.seed, local_files_only=source_dir is not None)
        pruning = prune_layers(model, selection["removed_layers"], strategy=args.drop_strategy)
    except ValueError as error:
        parser.error(str(error))
    print(f"Retained original layers: {pruning['retained_original_layers_1based']}", flush=True)
    print(f"Weight initialization: {args.init_mode} | {weight_initialization['components']} | "
          "All parameters trainable", flush=True)
    print(f"Parameters: {pruning['parameters_before']:,} -> {pruning['parameters_after']:,}", flush=True)
    print(f"Device: {'CUDA - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

    if not args.no_wandb:
        import wandb
        os.environ["WANDB_PROJECT"] = args.wandb_project
        if wandb.run is None:
            wandb.init(project=args.wandb_project, name=args.wandb_run_name,
                       config={**vars(args), "layer_pruning": pruning,
                               "weight_initialization": weight_initialization})
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("eval/*", step_metric="epoch")

    original_dataset = tokenize_records(train, tokenizer, args.max_length)
    train_dataset = original_dataset
    if args.aeda:
        from training_data import AedaEpochDataset
        train_dataset = AedaEpochDataset(
            train, original_dataset, tokenizer, args.max_length, seed=args.seed,
            num_aug=args.aeda_num_aug, punctuation_ratio=args.aeda_punctuation_ratio,
            excluded_texts=(row["text"] for row in validation),
        )
    eval_dataset = tokenize_records(validation, tokenizer, args.max_length)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir), learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="macro_f1", greater_is_better=True,
        report_to="none", run_name=args.wandb_run_name, seed=args.seed,
        dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_dataset,
        eval_dataset=eval_dataset, processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer), compute_metrics=compute_metrics,
    )
    if args.aeda:
        trainer.add_callback(AedaEpochCallback(train_dataset))
    epoch_metrics = EpochMetricsCallback(original_dataset, train_eval=args.train_eval)
    epoch_metrics.set_trainer(trainer)
    trainer.add_callback(epoch_metrics)
    timing_callback = TrainingTimingCallback()
    trainer.add_callback(timing_callback)
    early_stopping = MinEpochEarlyStoppingCallback(
        min_epochs=args.min_epochs, patience=args.early_stopping_patience, enabled=args.early_stopping)
    trainer.add_callback(early_stopping)
    synchronize_device(training_args)
    started = time.perf_counter()
    train_result = trainer.train()
    synchronize_device(training_args)
    total_seconds = time.perf_counter() - started
    timing = timing_callback.summary(total_seconds, train_result.metrics.get("train_runtime"))
    selected_epoch = best_checkpoint_epoch(trainer.state)
    print(f"Total training time: {format_duration(total_seconds)}")
    metrics = trainer.evaluate()
    if not args.no_wandb:
        import wandb
        wandb.finish()

    args.model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.model_dir))
    tokenizer.save_pretrained(str(args.model_dir))
    metadata = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "initialization": (("local_saved_model" if source_dir is not None else "pretrained_model")
                           if args.init_mode == "pretrained" else args.init_mode),
        "weight_initialization": weight_initialization,
        "layer_pruning": pruning, "num_hidden_layers": pruning["num_hidden_layers"],
        "label_mapping": {"False": 0, "True": 1},
        "aeda_mode": "per_epoch" if args.aeda else "off",
        "train_rows": len(train_dataset), "original_train_rows": len(train),
        "augmented_train_rows": len(train_dataset) - len(train),
        "validation_rows": len(validation), "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_epoch": selected_epoch, "best_metric": trainer.state.best_metric,
        "completed_epochs": trainer.state.epoch, "timing": timing,
        "early_stopping": early_stopping.summary(),
    }
    save_json(args.model_dir / "validation_metrics.json", metrics)
    save_json(args.model_dir / "training_metadata.json", metadata)
    report_path = args.model_dir / "training_report.md"
    write_training_report(report_path, metadata=metadata, validation_metrics=metrics, timing=timing)
    with report_path.open("a", encoding="utf-8") as handle:
        handle.write("\n## Encoder 층 제거 설정\n\n"
                     f"- 구조·토크나이저 및 가중치 참조: `{args.model_name}`\n"
                     f"- 초기화 방식: `{metadata['initialization']}`\n"
                     f"- 임베딩 초기값: `{weight_initialization['components']['embeddings']}`\n"
                     f"- 인코더 초기값: `{weight_initialization['components']['encoder']}`\n"
                     f"- 분류기 초기값: `{weight_initialization['components']['classifier']}`\n"
                     "- 임베딩은 토큰·위치·토큰 타입 임베딩과 임베딩 LayerNorm 전체를 의미\n"
                     "- 무작위 초기화는 RoBERTa 기본 규칙 사용(행렬 난수, bias 0, LayerNorm weight 1)\n"
                     "- 토크나이저 유지, 모든 파라미터 학습 가능(동결 없음)\n"
                     f"- 제거 전략: {pruning['strategy']}\n"
                     f"- 제거한 원래 층 번호: {pruning['removed_original_layers_1based']}\n"
                     f"- 저장 구조: {pruning['num_hidden_layers']}층 RoBERTa. 최소 1개 Encoder 유지\n"
                     f"- 남긴 원래 층 번호: {pruning['retained_original_layers_1based']}\n"
                     f"- 파라미터 수: {pruning['parameters_before']:,} → {pruning['parameters_after']:,}\n"
                     "- 기존 train.py와 원본 가중치 파일은 변경하지 않음\n"
                     "- 12층 모델에서 초기값을 구성한 뒤 층 제거; 초기화 후 남은 층의 가중치와 순서 유지\n")
    print(json.dumps(metrics, indent=2))
    print(f"Saved best {pruning['num_hidden_layers']}-layer model: {args.model_dir.resolve()}")
    print(f"Saved training report: {report_path.resolve()}")
    print(f'Final test command: python test.py --model-dir "{args.model_dir}"')


if __name__ == "__main__":
    main()
