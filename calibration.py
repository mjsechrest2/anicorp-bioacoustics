"""
AniCorp Phase 1 — Calibration & Selective Abstention Module (Pure NumPy/SciPy).
Implements:
- Scalar temperature scaling fit on held-out calibration split via NLL minimization
- ECE (15 equal-width bins), NLL, and multi-class Brier score
- Split conformal prediction sets at miscoverage alpha = 0.10
- Deterministic Stage-3 abstention gate (prob, entropy, conformal size, Mahalanobis OOD)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def nll_loss(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correct = (predictions == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def fit_temperature(cal_logits: np.ndarray, cal_y: np.ndarray) -> float:
    """Grid + golden-section refinement finding scalar T > 0 minimizing NLL on cal split."""
    grid = np.geomspace(0.1, 10.0, 120)
    losses = [nll_loss(softmax(cal_logits / t), cal_y) for t in grid]
    best_idx = int(np.argmin(losses))
    lo = grid[max(0, best_idx - 1)]
    hi = grid[min(len(grid) - 1, best_idx + 1)]
    # Simple local refinement
    for _ in range(30):
        m1 = lo + (hi - lo) * 0.382
        m2 = hi - (hi - lo) * 0.382
        if nll_loss(softmax(cal_logits / m1), cal_y) < nll_loss(softmax(cal_logits / m2), cal_y):
            hi = m2
        else:
            lo = m1
    return float((lo + hi) / 2.0)


def fit_conformal_quantile(cal_probs: np.ndarray, cal_y: np.ndarray, alpha: float = 0.10) -> float:
    """Compute finite-sample split conformal quantile q_hat for s(x,y) = 1 - p(y|x)."""
    n = len(cal_y)
    scores = 1.0 - cal_probs[np.arange(n), cal_y]
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def conformal_set(probs_1d: np.ndarray, q_hat: float) -> list[int]:
    threshold = 1.0 - q_hat
    return [int(i) for i, p in enumerate(probs_1d) if p >= threshold]


@dataclass
class AbstentionDecision:
    abstained: bool
    predicted_class: Optional[int]
    max_prob: float
    entropy: float
    conformal_indices: list[int]
    reason: Optional[str]


def decide_with_abstention(
    logits_1d: np.ndarray,
    temperature: float,
    q_hat: float,
    mahalanobis_dist: float = 0.0,
    alarm_class_idx: Optional[int] = 2,
    tau_prob: float = 0.65,
    tau_prob_alarm: float = 0.80,
    tau_entropy: float = 1.05,
    tau_ood: float = 4.5,
) -> AbstentionDecision:
    probs = softmax(logits_1d / max(temperature, 0.05))
    pred = int(np.argmax(probs))
    max_p = float(probs[pred])
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    cset = conformal_set(probs, q_hat)

    req_p = tau_prob_alarm if (alarm_class_idx is not None and pred == alarm_class_idx) else tau_prob
    reason = None
    if max_p < req_p:
        reason = f"LOW_CLASSIFIER_CONF({max_p:.3f}<{req_p:.2f})"
    elif len(cset) != 1:
        reason = f"CONFORMAL_SET_INVALID(size={len(cset)})"
    elif entropy > tau_entropy:
        reason = f"HIGH_ENTROPY({entropy:.3f}>{tau_entropy:.2f})"
    elif mahalanobis_dist > tau_ood:
        reason = f"OOD_ACOUSTICS({mahalanobis_dist:.2f}>{tau_ood:.2f})"

    return AbstentionDecision(
        abstained=reason is not None,
        predicted_class=None if reason is not None else pred,
        max_prob=max_p,
        entropy=entropy,
        conformal_indices=cset,
        reason=reason,
    )
