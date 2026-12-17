#!/usr/bin/env python3
"""Freeze seed-average BAFT evidence without confusing it with an ensemble.

User bootstrap intervals condition on the fitted seeds. Seed SD and paired
tests separately describe training variability. Never selects a model on test.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import softmax
from sklearn.metrics import f1_score

CONDITIONS = ("raw_native", "validation_gate_native", "validation_gate_hard_projection")
PATTERN = re.compile(r"(.+)_seed(\d+)_gold_test_predictions\.npz$")
LOWER = {"macro_unused", "ece", "amount_mae", "fee_mae", "balance_mae",
         "expected_accounting_residual_mae", "operational_accounting_residual_mae",
         "latent_acceleration_mse", "bound_excess_mse", "bound_violation_rate",
         "velocity_change_l2_mean", "transition_norm_mean", "bound_excess_mean"}
CONFIRMATORY = {"accuracy", "financially_valid_accuracy", "operational_accounting_residual_mae",
                "balance_mae", "latent_acceleration_mse", "bound_excess_mse"}

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def holm(values):
    values = np.asarray(values, float)
    out = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    order = valid[np.argsort(values[valid])]
    if len(order):
        out[order] = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(order), 0, -1)))
    return out

def evaluate(pred, eta, projected, n_classes):
    """Return per-event additive endpoints and correctly recomputed nonlinear metrics."""
    current_raw = pred["current_balance"].astype(float)
    current = np.maximum(current_raw, 0)
    penalty = pred["p_debit"] * np.maximum(pred["amount"] + pred["fee"] - current[:, None], 0) / (current[:, None] + 10.)
    probability = softmax(pred["logits"] - eta * np.clip(penalty, 0, 25), axis=1)
    chosen = probability.argmax(1)
    rows = np.arange(len(chosen))
    p = pred["p_debit"][rows, chosen].astype(float)
    direction = (p >= .5).astype(int)
    amount = pred["amount"][rows, chosen].astype(float)
    fee = pred["fee"][rows, chosen].astype(float)
    hard = current_raw + (1 - 2 * direction) * amount - direction * fee
    expected = current_raw + (1 - 2 * p) * amount - p * fee
    balance = hard if projected else pred["balance"][rows, chosen].astype(float)
    er, hr = np.abs(balance - expected), np.abs(balance - hard)
    feasible = (direction == 0) | (amount + fee <= current + .01)
    correct = chosen == pred["y"]
    direction_correct = direction == pred["target_direction"]
    prior = np.maximum(1., .05 * np.maximum(current, 1.))
    strict = np.maximum(.10, .01 * np.maximum(current, 1.))
    top = np.argpartition(-probability, min(3, n_classes) - 1, axis=1)[:, :min(3, n_classes)]
    arrays = {
        "accuracy": correct,
        "top3": np.any(top == pred["y"][:, None], axis=1),
        "direction_accuracy": direction_correct,
        "predicted_feasible_rate": feasible,
        "financially_valid_accuracy": correct & feasible,
        "joint_financially_valid_accuracy": correct & direction_correct & feasible,
        "expected_accounting_residual_mae": er,
        "operational_accounting_residual_mae": hr,
        "balance_mae": np.abs(balance - pred["target_balance"]),
        "amount_mae": np.abs(amount - pred["target_amount"]),
        "fee_mae": np.abs(fee - pred["target_fee"]),
    }
    for definition, error in (("expected", er), ("operational", hr)):
        for label, tolerance in (("prior", prior), ("strict", strict)):
            coherent = feasible & (error <= tolerance)
            arrays[f"{definition}_sps_{label}"] = coherent
            arrays[f"{definition}_financially_coherent_accuracy_{label}"] = correct & coherent
    arrays = {key: np.asarray(value, float) for key, value in arrays.items()}
    point = {key: float(value.mean()) for key, value in arrays.items()}
    point["macro_f1"] = float(f1_score(pred["y"], chosen, labels=np.arange(n_classes), average="macro", zero_division=0))
    confidence = probability.max(1)
    ece = 0.
    for lower, upper in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    point["ece"] = float(ece)
    return arrays, point

def paired_statistics(left, right):
    difference = np.asarray(left, float) - np.asarray(right, float)
    n = len(difference)
    average = float(difference.mean())
    sd = float(difference.std(ddof=1)) if n > 1 else np.nan
    if n > 1 and sd > 0:
        t_p = float(stats.ttest_1samp(difference, 0).pvalue)
        delta = float(stats.t.ppf(.975, n - 1) * sd / np.sqrt(n))
        dz = average / sd
    else:
        t_p = 1. if average == 0 else np.nan
        delta, dz = (0., np.nan) if n > 1 else (np.nan, np.nan)
    # Exhaustive paired sign flips: exact under sign-exchangeability, n<=5 here.
    if n <= 20:
        signs = 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) - 1
        random_effects = np.mean(signs * difference, axis=1)
        sign_p = float(np.mean(np.abs(random_effects) >= abs(average) - 1e-14))
    else:
        sign_p = np.nan
    try:
        wp = float(stats.wilcoxon(difference, method="exact").pvalue) if np.all(difference != 0) else np.nan
    except ValueError:
        wp = np.nan
    return {"paired_seeds": n, "absolute_effect": average,
            "seed_effect_ci95_low": average - delta, "seed_effect_ci95_high": average + delta,
            "paired_difference_sd": sd, "cohen_dz": dz, "seed_t_p": t_p,
            "seed_wilcoxon_exact_p": wp, "seed_signflip_exact_p": sign_p}

def centered_bootstrap_p(left_draws, right_draws, observed_effect):
    """Inclusive null-centered test with ties protected against roundoff.

    Subtraction can turn equal resampled model means into an O(eps) effect.
    Scale tie tolerance by the parent means, before this cancellation, plus
    the observed-effect terms used in centering and comparison. The 100-eps
    factor is a practical floating-point tie rule, not a worst-case bound
    on an arbitrary BLAS reduction. It changes only the test's boundary
    classification; bootstrap draws, estimates and intervals are unchanged.

    The 100-eps convention follows the floating-point tie discussion in
    scipy.stats.permutation_test; this adaptation additionally uses the
    parent-mean scale to account for cancellation before centering:
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html
    This remains the existing approximate bootstrap test, not a permutation
    test or a claim of exact finite-sample inference.
    """
    left_draws = np.asarray(left_draws, dtype=float)
    right_draws = np.asarray(right_draws, dtype=float)
    centered = (left_draws - right_draws) - observed_effect
    tolerance = 100 * np.finfo(float).eps * (
        np.abs(left_draws) + np.abs(right_draws) + 2 * abs(observed_effect)
    )
    extreme = np.abs(centered) >= abs(observed_effect) - tolerance
    return float((1 + np.count_nonzero(extreme)) / (len(centered) + 1))


