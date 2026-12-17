#!/usr/bin/env python3
"""Train one neural Gold-target benchmark model and one independent seed."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from gold_models import GoldSequenceModel, LossWeights, MODEL_SPECS


ETA_GRID = [0.0, 0.05, 0.10, 0.20, 0.40, 0.80, 1.20, 2.00]


class SequenceDataset(Dataset):
    def __init__(self, tensors: dict[str, torch.Tensor], indices: np.ndarray):
        self.tensors = tensors
        self.indices = torch.from_numpy(indices.astype(np.int64, copy=False))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        idx = self.indices[position]
        return (
            self.tensors["history_cat"][idx],
            self.tensors["history_num"][idx],
            self.tensors["history_gap_seconds"][idx],
            self.tensors["history_balance_raw"][idx],
            self.tensors["target_service"][idx],
            self.tensors["target_direction"][idx],
            self.tensors["target_numeric"][idx],
            self.tensors["target_amount_raw"][idx],
            self.tensors["target_fee_raw"][idx],
            self.tensors["target_balance_raw"][idx],
            self.tensors["current_balance"][idx],
            idx,
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ece_score(probabilities: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = predictions == labels
    ece = 0.0
    boundaries = np.linspace(0, 1, bins + 1)
    for low, high in zip(boundaries[:-1], boundaries[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def metrics_for_eta(pred: dict[str, np.ndarray], eta: float, n_classes: int) -> dict[str, float]:
    current = np.maximum(pred["current_balance"], 0)
    penalty = pred["p_debit"] * np.maximum(pred["amount"] + pred["fee"] - current[:, None], 0) / (current[:, None] + 10.0)
    adjusted = pred["logits"] - eta * np.clip(penalty, 0, 25)
    probabilities = softmax(adjusted)
    chosen = probabilities.argmax(axis=1)
    batch = np.arange(len(chosen))
    chosen_p_debit = pred["p_debit"][batch, chosen]
    chosen_direction = (chosen_p_debit >= 0.5).astype(np.int8)
    chosen_amount = pred["amount"][batch, chosen]
    chosen_fee = pred["fee"][batch, chosen]
    chosen_balance = pred["balance"][batch, chosen]
    predicted_feasible = (chosen_direction == 0) | ((chosen_amount + chosen_fee) <= (current + 0.01))
    identity = pred["current_balance"] + (1 - 2 * chosen_direction) * chosen_amount - chosen_direction * chosen_fee
    accounting_residual = chosen_balance - identity
    prior_tolerance = np.maximum(1.0, 0.05 * np.maximum(current, 1.0))
    strict_tolerance = np.maximum(0.10, 0.01 * np.maximum(current, 1.0))
    accounting_close_prior = np.abs(accounting_residual) <= prior_tolerance
    accounting_close_strict = np.abs(accounting_residual) <= strict_tolerance
    labels = pred["y"]
    correct = chosen == labels
    top_k = min(3, n_classes)
    top3 = np.argpartition(-probabilities, top_k - 1, axis=1)[:, :top_k]
    return {
        "eta": float(eta),
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, chosen)),
        "macro_f1": float(f1_score(labels, chosen, labels=np.arange(n_classes), average="macro", zero_division=0)),
        "top3": float(np.mean(np.any(top3 == labels[:, None], axis=1))),
        "predicted_feasible_rate": float(predicted_feasible.mean()),
        "financially_valid_accuracy": float((correct & predicted_feasible).mean()),
        "financially_coherent_accuracy_prior": float((correct & predicted_feasible & accounting_close_prior).mean()),
        "financially_coherent_accuracy_strict": float((correct & predicted_feasible & accounting_close_strict).mean()),
        "sps_prior": float((predicted_feasible & accounting_close_prior).mean()),
        "sps_strict": float((predicted_feasible & accounting_close_strict).mean()),
        "accounting_residual_mae": float(np.mean(np.abs(accounting_residual))),
        "balance_mae": float(np.mean(np.abs(chosen_balance - pred["target_balance"]))),
        "amount_mae": float(np.mean(np.abs(chosen_amount - pred["target_amount"]))),
        "fee_mae": float(np.mean(np.abs(chosen_fee - pred["target_fee"]))),
        "ece": ece_score(probabilities, labels),
        "mean_confidence": float(probabilities.max(axis=1).mean()),
    }


def choose_eta(pred: dict[str, np.ndarray], n_classes: int, noninferiority_margin: float = 0.002) -> tuple[dict, list[dict]]:
    grid = [metrics_for_eta(pred, eta, n_classes) for eta in ETA_GRID]
    raw_accuracy = grid[0]["accuracy"]
    eligible = [row for row in grid if row["accuracy"] >= raw_accuracy - noninferiority_margin]
    selected = max(
        eligible,
        key=lambda row: (
            row["financially_valid_accuracy"],
            row["financially_coherent_accuracy_strict"],
            row["accuracy"],
            row["macro_f1"],
            -row["eta"],
        ),
    )
    return selected, grid


@torch.inference_mode()
def predict(model: GoldSequenceModel, loader: DataLoader, tensors: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    model.eval()
    collected: dict[str, list[np.ndarray]] = {
        key: [] for key in ["index", "y", "logits", "p_debit", "amount", "fee", "balance", "current_balance", "target_amount", "target_fee", "target_balance"]
    }
    for batch in loader:
        cat, num, gap, history_balance, service, _, _, target_amount, target_fee, target_balance, current, idx = batch
        outputs = model(cat, num, gap)
        decoded = model.decode_candidates(outputs, current)
        values = {
            "index": idx,
            "y": service,
            "logits": outputs["logits"],
            "p_debit": decoded["p_debit"],
            "amount": decoded["amount"],
            "fee": decoded["fee"],
            "balance": decoded["balance"],
            "current_balance": current,
            "target_amount": target_amount,
            "target_fee": target_fee,
            "target_balance": target_balance,
        }
        for key, value in values.items():
            collected[key].append(value.detach().cpu().numpy())
    result = {key: np.concatenate(parts, axis=0) for key, parts in collected.items()}
    order = np.argsort(result["index"])
    return {key: value[order] for key, value in result.items()}


def make_loader(tensors: dict[str, torch.Tensor], indices: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        SequenceDataset(tensors, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )


def class_weights(target: np.ndarray, train_indices: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(target[train_indices], minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes, dtype=np.float64)
    nonzero = counts > 0
    weights[nonzero] = (counts[nonzero].sum() / (nonzero.sum() * counts[nonzero])) ** 0.25
    weights[nonzero] /= weights[nonzero].mean()
    return weights.astype(np.float32)


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--model", choices=sorted(MODEL_SPECS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--eta-train", type=float, default=0.20)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Hyperparameter-development mode: train and evaluate validation only; never touch a test cohort.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    set_seed(args.seed)
    arrays = np.load(args.cache)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    tensor_names = [
        "history_cat", "history_num", "history_gap_seconds", "history_balance_raw", "target_service",
        "target_direction", "target_numeric", "target_amount_raw", "target_fee_raw", "target_balance_raw", "current_balance",
    ]
    tensors = {name: torch.from_numpy(arrays[name]) for name in tensor_names}
    split = arrays["split"]
    gold = arrays["gold_target"].astype(bool)
    strict = arrays["strict_gold"].astype(bool)
    known = arrays["target_label_known"].astype(bool)
    train_idx = np.flatnonzero((split == 0) & gold)
    val_idx = np.flatnonzero((split == 1) & gold)
    primary_test_idx = np.flatnonzero((split == 2) & gold)
    strict_test_idx = np.flatnonzero((split == 2) & strict)
    robustness_test_idx = np.flatnonzero((split == 2) & known)
    n_classes = len(metadata["target_services"])
    weights_np = class_weights(arrays["target_service"], train_idx, n_classes)

    model = GoldSequenceModel(
        n_tabs=len(metadata["tabs"]),
        n_input_services=len(metadata["input_services"]),
        n_target_services=n_classes,
        n_numeric=len(metadata["numeric_features"]),
        seq_len=metadata["history_length"],
        d_model=args.d_model,
        n_heads=4,
        ff_dim=args.d_model * 2,
        layers=args.layers,
        dropout=0.10,
        target_mean=torch.from_numpy(arrays["target_mean"]),
        target_std=torch.from_numpy(arrays["target_std"]),
        class_weights=torch.from_numpy(weights_np),
        debit_id=metadata["debit_id"],
        eta_train=args.eta_train,
        **MODEL_SPECS[args.model],
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    weights = LossWeights()
    train_loader = make_loader(tensors, train_idx, args.batch_size, True, args.seed)
    val_loader = make_loader(tensors, val_idx, args.batch_size * 2, False, args.seed)

    epoch_states = []
    best_validation_accuracy = -math.inf
    best_epoch = 0
    bad_epochs = 0
    epochs_log = []
    training_started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        totals = {key: 0.0 for key in ["total", "service", "direction", "amount", "fee", "balance", "accounting", "feasibility", "smooth", "bound"]}
        seen = 0
        for batch in train_loader:
            cat, num, gap, history_balance, service, direction, target_numeric, _, _, target_balance, current, _ = batch
            optimizer.zero_grad(set_to_none=True)
            outputs = model(cat, num, gap)
            loss, logs = model.objective(
                outputs, service, direction, target_numeric, target_balance, current, gap, history_balance, weights
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            batch_n = len(service)
            seen += batch_n
            for key in totals:
                totals[key] += logs[key] * batch_n

        val_pred = predict(model, val_loader, tensors)
        selected_val, val_grid = choose_eta(val_pred, n_classes)
        epoch_log = {
            "epoch": epoch,
            "seconds": time.perf_counter() - epoch_started,
            "training_losses": {name: value / seen for name, value in totals.items()},
            "validation_selected": selected_val,
        }
        epochs_log.append(epoch_log)
        epoch_states.append(copy.deepcopy(model.state_dict()))
        print(json.dumps({"model": args.model, "seed": args.seed, **epoch_log}), flush=True)
        if selected_val["accuracy"] > best_validation_accuracy:
            best_validation_accuracy = selected_val["accuracy"]
            bad_epochs = 0
        else:
            bad_epochs += 1
            if epoch >= 4 and bad_epochs >= args.patience:
                break

    training_seconds = time.perf_counter() - training_started
    if not epoch_states:
        raise RuntimeError("Training produced no checkpoint")
    # Checkpoint selection mirrors the feasibility-gate rule: preserve
    # next-service performance first, then maximize financial validity among
    # epochs within 0.2 percentage points of the best validation accuracy.
    maximum_accuracy = max(item["validation_selected"]["accuracy"] for item in epochs_log)
    eligible_epochs = [
        (index, item) for index, item in enumerate(epochs_log)
        if item["validation_selected"]["accuracy"] >= maximum_accuracy - 0.002
    ]
    selected_index, selected_epoch_log = max(
        eligible_epochs,
        key=lambda pair: (
            pair[1]["validation_selected"]["financially_valid_accuracy"],
            pair[1]["validation_selected"]["accuracy"],
            pair[1]["validation_selected"]["macro_f1"],
        ),
    )
    best_state = epoch_states[selected_index]
    best_epoch = selected_epoch_log["epoch"]
    model.load_state_dict(best_state)
    val_pred = predict(model, val_loader, tensors)
    selected_val, validation_grid = choose_eta(val_pred, n_classes)
    selected_eta = selected_val["eta"]

    if args.validation_only:
        stem = f"{args.model}_seed{args.seed}_d{args.d_model}_l{args.layers}_validation_only"
        checkpoint_path = args.output_dir / f"{stem}.pt"
        torch.save({"model_state": best_state, "model_spec": MODEL_SPECS[args.model], "args": vars(args)}, checkpoint_path)
        result = {
            "mode": "validation_only_no_test_evaluation",
            "model": args.model,
            "seed": args.seed,
            "architecture": MODEL_SPECS[args.model],
            "hyperparameters": {
                "d_model": args.d_model,
                "layers": args.layers,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "loss_weights": vars(weights),
                "max_epochs": args.epochs,
                "patience": args.patience,
            },
            "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
            "best_epoch": best_epoch,
            "epochs_completed": len(epochs_log),
            "selected_eta_validation_only": selected_eta,
            "validation_selected": selected_val,
            "validation_grid": validation_grid,
            "epochs": epochs_log,
            "resources": {
                "training_wall_seconds": training_seconds,
                "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                "cpu": cpu_name(),
                "logical_cpus_visible": os.cpu_count(),
                "torch_threads": torch.get_num_threads(),
                "accelerator": "CPU",
                "torch_version": torch.__version__,
                "python_version": platform.python_version(),
            },
        }
        result_path = args.output_dir / f"{stem}.json"
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"completed": str(result_path), "validation_only": True, "validation": selected_val}, indent=2))
        return

    cohort_indices = {
        "gold_test": primary_test_idx,
        "strict_gold_test": strict_test_idx,
        "all_known_test": robustness_test_idx,
    }
    cohort_results = {}
    inference_seconds = {}
    primary_predictions = None
    for cohort_name, indices in cohort_indices.items():
        loader = make_loader(tensors, indices, args.batch_size * 2, False, args.seed)
        started = time.perf_counter()
        predictions = predict(model, loader, tensors)
        inference_seconds[cohort_name] = time.perf_counter() - started
        cohort_results[cohort_name] = {
            "raw": metrics_for_eta(predictions, 0.0, n_classes),
            "gated": metrics_for_eta(predictions, selected_eta, n_classes),
        }
        if cohort_name == "gold_test":
            primary_predictions = predictions

    stem = f"{args.model}_seed{args.seed}"
    checkpoint_path = args.output_dir / f"{stem}.pt"
    torch.save({"model_state": best_state, "model_spec": MODEL_SPECS[args.model], "args": vars(args)}, checkpoint_path)
    assert primary_predictions is not None
    primary_idx = primary_predictions["index"].astype(np.int64)
    np.savez_compressed(
        args.output_dir / f"{stem}_gold_test_predictions.npz",
        **primary_predictions,
        user_code=arrays["user_code"][primary_idx],
        sequence_id=arrays["sequence_id"][primary_idx],
        strict_gold=arrays["strict_gold"][primary_idx],
        selected_eta=np.asarray([selected_eta], dtype=np.float32),
    )

    result = {
        "model": args.model,
        "seed": args.seed,
        "architecture": MODEL_SPECS[args.model],
        "mathematical_components": {
            "time_aware_attention": MODEL_SPECS[args.model]["time_aware"],
            "latent_smoothness": MODEL_SPECS[args.model]["latent_controls"],
            "balance_aware_bound": MODEL_SPECS[args.model]["latent_controls"],
            "accounting_by_construction": MODEL_SPECS[args.model]["accounting"],
            "feasibility_training": MODEL_SPECS[args.model]["feasibility_training"],
            "multiscale_behavior_profile": MODEL_SPECS[args.model]["behavior_profile"],
        },
        "hyperparameters": {
            "d_model": args.d_model,
            "layers": args.layers,
            "heads": 4 if MODEL_SPECS[args.model]["encoder_type"] == "transformer" else None,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "loss_weights": vars(weights),
            "class_weights": weights_np.tolist(),
            "max_epochs": args.epochs,
            "patience": args.patience,
            "eta_train": args.eta_train if MODEL_SPECS[args.model]["feasibility_training"] else 0.0,
        },
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "best_epoch": best_epoch,
        "epochs_completed": len(epochs_log),
        "selected_eta_validation_only": selected_eta,
        "validation_selected": selected_val,
        "validation_grid": validation_grid,
        "cohort_results": cohort_results,
        "epochs": epochs_log,
        "resources": {
            "training_wall_seconds": training_seconds,
            "inference_wall_seconds": inference_seconds,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "cpu": cpu_name(),
            "logical_cpus_visible": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "accelerator": "CPU",
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
        },
    }
    result_path = args.output_dir / f"{stem}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"completed": str(result_path), "best_epoch": best_epoch, "selected_eta": selected_eta, "gold_test": cohort_results["gold_test"]}, indent=2))


if __name__ == "__main__":
    main()
