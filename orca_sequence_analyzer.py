"""
Project Echo v2.1 — Information-Theoretic Orca Call Sequence Analyzer.

Targets the open research gap identified in Echo's 10-agent literature review:
  - Order-0 (marginal), Order-1 (Markov bigram), and Order-2 (trigram) Shannon
    entropy rates in bits/call.
  - Bigram/trigram repetition counts and permutation-test p-value comparing
    observed sequential predictability (H0 - H1) against shuffled sequences
    (cf. Selbmann et al. 2023, Sci. Rep. 13:21771).
  - Zipf rank-frequency log-log slope and Menzerath-Altmann duration slope
    (cf. Youngblood 2025, Sci. Adv., doi:10.1126/sciadv.ads6014).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class SequenceReport:
    n_calls: int
    n_unique_types: int
    entropy_h0_bits: float
    entropy_h1_bits: float
    entropy_h2_bits: float
    predictability_gain_h0_h1: float
    permutation_p_value: float
    top_bigrams: list[dict[str, Any]]
    top_trigrams: list[dict[str, Any]]
    zipf_log_slope: float
    menzerath_slope: float | None
    n_bouts: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _shannon_entropy(counts: Counter[Any]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def conditional_entropy_order_k(tokens: list[str], k: int) -> float:
    """Empirical conditional entropy H(X_t | X_{t-k}, ..., X_{t-1}) in bits/call."""
    if k <= 0:
        return _shannon_entropy(Counter(tokens))
    if len(tokens) <= k:
        return 0.0
    ctx_next: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    ctx_totals: Counter[tuple[str, ...]] = Counter()
    for i in range(k, len(tokens)):
        ctx = tuple(tokens[i - k : i])
        nxt = tokens[i]
        ctx_next[ctx][nxt] += 1
        ctx_totals[ctx] += 1
    total_events = sum(ctx_totals.values())
    if total_events <= 0:
        return 0.0
    h_cond = 0.0
    for ctx, c_total in ctx_totals.items():
        p_ctx = c_total / total_events
        h_cond += p_ctx * _shannon_entropy(ctx_next[ctx])
    return h_cond


def zipf_rank_frequency_slope(tokens: list[str]) -> float:
    """OLS slope of log10(frequency) vs log10(rank). Negative ~ -1.0 is Zipf-like."""
    counts = sorted(Counter(tokens).values(), reverse=True)
    if len(counts) < 2:
        return 0.0
    ranks = np.log10(np.arange(1, len(counts) + 1, dtype=np.float64))
    freqs = np.log10(np.asarray(counts, dtype=np.float64))
    slope, _intercept = np.polyfit(ranks, freqs, 1)
    return round(float(slope), 4)


def menzerath_slope(
    bouts: list[list[tuple[str, float]]] | None,
) -> float | None:
    """
    OLS slope of log(mean_call_duration_ms) vs log(bout_length_calls).
    Negative slope = Menzerath shortening; neutral/positive observed in O. orca
    (Youngblood 2025, Sci. Adv.).
    """
    if not bouts:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for bout in bouts:
        if len(bout) < 2:
            continue
        durs = [d for _tok, d in bout if d > 0.0]
        if not durs:
            continue
        xs.append(math.log(len(bout)))
        ys.append(math.log(sum(durs) / len(durs)))
    if len(xs) < 2 or len(set(xs)) < 2:
        return None
    slope, _intercept = np.polyfit(np.asarray(xs), np.asarray(ys), 1)
    return round(float(slope), 4)


def analyze_call_sequence(
    tokens: list[str],
    *,
    bouts: list[list[tuple[str, float]]] | None = None,
    n_permutations: int = 200,
    seed: int = 42,
    top_n: int = 5,
) -> SequenceReport:
    """Run full information-theoretic and Zipf/Menzerath audit on discrete call tokens."""
    if len(tokens) < 4:
        raise ValueError("Need at least 4 call tokens for order-2 sequence analysis.")

    h0 = conditional_entropy_order_k(tokens, 0)
    h1 = conditional_entropy_order_k(tokens, 1)
    h2 = conditional_entropy_order_k(tokens, 2)
    gain = h0 - h1

    rng = np.random.default_rng(seed)
    ge_count = 0
    arr = np.array(tokens, dtype=object)
    for _ in range(n_permutations):
        perm = rng.permutation(arr).tolist()
        perm_gain = h0 - conditional_entropy_order_k(perm, 1)
        if perm_gain >= gain - 1e-12:
            ge_count += 1
    p_val = (ge_count + 1) / (n_permutations + 1)

    bigrams = Counter(zip(tokens[:-1], tokens[1:]))
    trigrams = Counter(zip(tokens[:-2], tokens[1:-1], tokens[2:]))
    top_bi = [{"ngram": list(k), "count": v} for k, v in bigrams.most_common(top_n)]
    top_tri = [{"ngram": list(k), "count": v} for k, v in trigrams.most_common(top_n)]

    return SequenceReport(
        n_calls=len(tokens),
        n_unique_types=len(set(tokens)),
        entropy_h0_bits=round(h0, 4),
        entropy_h1_bits=round(h1, 4),
        entropy_h2_bits=round(h2, 4),
        predictability_gain_h0_h1=round(gain, 4),
        permutation_p_value=round(p_val, 4),
        top_bigrams=top_bi,
        top_trigrams=top_tri,
        zipf_log_slope=zipf_rank_frequency_slope(tokens),
        menzerath_slope=menzerath_slope(bouts),
        n_bouts=len(bouts) if bouts else 0,
    )
