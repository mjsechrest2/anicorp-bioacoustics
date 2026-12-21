"""
AniCorp Phase 1 v1.1 — BORIS Ethogram Inter-Rater Reliability (IRR) & Promotion Gate.
Computes Cohen's kappa, PABAK, Krippendorff's alpha (nominal), and Positive Agreement (P_pos),
then enforces rarity-stratified PASS / HOLD / FAIL promotion thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass
class IRRReport:
    code: str
    rarity: str
    n_items: int
    n_pos_mean: float
    prevalence: float
    cohen_kappa: float
    pabak: float
    krippendorff_alpha: float
    p_pos: float
    decision: str  # PASS | HOLD | FAIL
    reason: str


def binary_agreement_metrics(r1: Sequence[int], r2: Sequence[int]) -> tuple[float, float, float, float, float]:
    """Return (kappa, pabak, alpha_nominal, p_pos, prevalence) for binary 0/1 annotations."""
    a = np.asarray(r1, dtype=int)
    b = np.asarray(r2, dtype=int)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Rater vectors must be non-empty and equal length.")

    n = float(len(a))
    tp = float(np.sum((a == 1) & (b == 1)))
    tn = float(np.sum((a == 0) & (b == 0)))
    fp = float(np.sum((a == 0) & (b == 1)))
    fn = float(np.sum((a == 1) & (b == 0)))

    po = (tp + tn) / n
    p_yes_1 = (tp + fn) / n
    p_yes_2 = (tp + fp) / n
    pe = p_yes_1 * p_yes_2 + (1.0 - p_yes_1) * (1.0 - p_yes_2)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
    pabak = 2.0 * po - 1.0

    # Nominal Krippendorff's alpha for 2 raters on binary labels
    do = (fp + fn) / n
    p1_total = (2.0 * tp + fp + fn) / (2.0 * n)
    p0_total = 1.0 - p1_total
    de = 2.0 * p1_total * p0_total * (2.0 * n / max(2.0 * n - 1.0, 1.0))
    alpha = 1.0 if de < 1e-12 else 1.0 - (do / de)

    denom_pos = 2.0 * tp + fp + fn
    p_pos = 1.0 if denom_pos == 0 else (2.0 * tp) / denom_pos
    prevalence = p1_total
    return float(kappa), float(pabak), float(alpha), float(p_pos), float(prevalence)


def evaluate_code_promotion(
    code: str,
    r1: Sequence[int],
    r2: Sequence[int],
    n_distinct_dogs: int = 5,
) -> IRRReport:
    kappa, pabak, alpha, p_pos, prev = binary_agreement_metrics(r1, r2)
    n_pos_mean = float(0.5 * (np.sum(r1) + np.sum(r2)))

    if prev >= 0.15:
        rarity = "common"
        if kappa >= 0.80 and alpha >= 0.80:
            dec, reason = "PASS", "Meets common floor (kappa>=0.80, alpha>=0.80)"
        elif kappa >= 0.67 and alpha >= 0.67:
            dec, reason = "HOLD", "Adjudicate all disagreements before ML promotion"
        else:
            dec, reason = "FAIL", "Below common floor (<0.67); rewrite ethogram boundary"
    elif prev >= 0.05:
        rarity = "moderate"
        if kappa >= 0.70 and alpha >= 0.75 and pabak >= 0.80:
            dec, reason = "PASS", "Meets moderate floor (kappa>=0.70, alpha>=0.75, PABAK>=0.80)"
        elif kappa >= 0.60 and alpha >= 0.67 and pabak >= 0.75:
            dec, reason = "HOLD", "Senior review + enrich batch"
        else:
            dec, reason = "FAIL", "Below moderate floor; rewrite ethogram boundary"
    else:
        rarity = "rare"
        if pabak >= 0.90 and p_pos >= 0.75 and alpha >= 0.67 and n_pos_mean >= 30 and n_distinct_dogs >= 5:
            dec, reason = "PASS", "Meets rare floor (PABAK>=0.90, P_pos>=0.75, alpha>=0.67, >=30 pos, >=5 dogs)"
        elif pabak >= 0.80 and p_pos >= 0.60:
            dec, reason = "HOLD", "Hold out of auto-train; 100% adjudicated (or need >=30 pos / >=5 dogs)"
        else:
            dec, reason = "FAIL", "Below rare floor (PABAK<0.80 or P_pos<0.60)"

    return IRRReport(
        code=code,
        rarity=rarity,
        n_items=len(r1),
        n_pos_mean=round(n_pos_mean, 1),
        prevalence=round(prev, 4),
        cohen_kappa=round(kappa, 4),
        pabak=round(pabak, 4),
        krippendorff_alpha=round(alpha, 4),
        p_pos=round(p_pos, 4),
        decision=dec,
        reason=reason,
    )
