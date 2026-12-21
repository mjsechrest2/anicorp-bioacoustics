"""
Project Echo v2.3 — Adaptive Noise-Floor Orca Acoustic Unit Detector.

DSP bands grounded in Veirs et al. (2016), Bergler et al. (2019), and Au et al. (2004):
  - VESSEL_NOISE       (20 – 800 Hz)        ship cavitation peak rejection (<800 Hz)
  - PULSED_CALL        (800 – 10,000 Hz)    SRKW discrete S-call harmonics / sidebands
  - WHISTLE            (4,000 – 16,000 Hz)  narrowband tonal FM contours
  - ECHOLOCATION_CLICK (12,000 – 45,000 Hz) broadband transient clicks (sr >= 96 kHz)

v2.3 adds `analyze_orca_stream(...)` using per-clip 25th-percentile ambient noise
floors so quiet real-world hydrophones (e.g. -90 to -100 dBFS/bin on Lime Kiln
250 kHz recordings) accurately surface echolocation clicks, whistles, and calls.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


ORCA_BANDS_HZ: dict[str, tuple[float, float]] = {
    "vessel_low": (20.0, 800.0),
    "pulsed_call": (800.0, 10000.0),
    "whistle": (4000.0, 16000.0),
    "click_hf": (12000.0, 45000.0),
}


@dataclass
class OrcaUnitSummary:
    sample_rate_hz: int
    duration_sec: float
    vessel_dbfs: float
    pulsed_call_dbfs: float
    whistle_dbfs: float
    click_hf_dbfs: float | None
    snr_call_over_vessel_db: float
    spectral_flatness_whistle: float
    crest_factor_hf: float | None
    vessel_masked: bool
    dominant_unit: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _band_power(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float) -> tuple[float, np.ndarray]:
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(mask):
        return 0.0, np.array([], dtype=np.float64)
    vals = psd[mask]
    return float(np.mean(vals)), vals


def _to_dbfs(power: float) -> float:
    return round(float(10.0 * np.log10(max(power, 1e-18))), 2)


def analyze_orca_window(
    signal: np.ndarray,
    sample_rate_hz: int,
    *,
    vessel_mask_threshold_db: float = 0.0,
    whistle_flatness_max: float = 0.25,
    click_crest_min: float = 6.0,
    click_min_dbfs: float = -75.0,
) -> OrcaUnitSummary:
    """Classify a single mono hydrophone window (absolute-floor mode for isolated clips)."""
    x = np.asarray(signal, dtype=np.float64).ravel()
    if x.size < 256:
        raise ValueError("Signal must contain at least 256 samples.")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive.")

    x = x - np.mean(x)
    win = np.hanning(x.size)
    spec = np.fft.rfft(x * win)
    mag2 = (np.abs(spec) ** 2) / max(np.sum(win ** 2) * x.size, 1e-18)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate_hz)

    nyquist = sample_rate_hz / 2.0
    p_vessel, _ = _band_power(freqs, mag2, *ORCA_BANDS_HZ["vessel_low"])
    p_call, _ = _band_power(freqs, mag2, ORCA_BANDS_HZ["pulsed_call"][0], min(ORCA_BANDS_HZ["pulsed_call"][1], nyquist))
    p_whistle, whistle_vals = _band_power(freqs, mag2, ORCA_BANDS_HZ["whistle"][0], min(ORCA_BANDS_HZ["whistle"][1], nyquist))

    has_hf = nyquist >= 24000.0
    p_click: float | None = None
    click_crest: float | None = None
    if has_hf:
        f_hi = min(ORCA_BANDS_HZ["click_hf"][1], nyquist)
        p_click_val, _ = _band_power(freqs, mag2, ORCA_BANDS_HZ["click_hf"][0], f_hi)
        p_click = _to_dbfs(p_click_val)
        hf_band = (freqs >= ORCA_BANDS_HZ["click_hf"][0]) & (freqs <= f_hi)
        hf_spec = np.where(hf_band, spec, 0.0)
        hf_sig = np.fft.irfft(hf_spec, n=x.size)
        hf_rms = float(np.sqrt(np.mean(hf_sig ** 2) + 1e-18))
        hf_peak = float(np.max(np.abs(hf_sig)))
        click_crest = round(hf_peak / hf_rms, 2) if hf_rms > 1e-12 else 0.0

    if whistle_vals.size > 0:
        safe = np.maximum(whistle_vals, 1e-18)
        gmean = float(np.exp(np.mean(np.log(safe))))
        amean = float(np.mean(safe))
        flatness = round(gmean / max(amean, 1e-18), 4)
    else:
        flatness = 1.0

    vessel_db = _to_dbfs(p_vessel)
    call_db = _to_dbfs(p_call)
    whistle_db = _to_dbfs(p_whistle)
    snr_call_vessel = round(call_db - vessel_db, 2)
    masked = vessel_db > -25.0 and snr_call_vessel < vessel_mask_threshold_db

    if (
        click_crest is not None
        and p_click is not None
        and p_click >= click_min_dbfs
        and click_crest >= click_crest_min
        and p_click > (vessel_db - 18.0)
    ):
        dom = "ECHOLOCATION_CLICK"
    elif flatness <= whistle_flatness_max and whistle_db >= call_db - 6.0 and whistle_db > -70.0:
        dom = "WHISTLE"
    elif masked:
        dom = "VESSEL_MASKED"
    elif call_db > -65.0 and snr_call_vessel >= vessel_mask_threshold_db:
        dom = "PULSED_CALL"
    else:
        dom = "AMBIENT"

    return OrcaUnitSummary(
        sample_rate_hz=sample_rate_hz,
        duration_sec=round(x.size / sample_rate_hz, 4),
        vessel_dbfs=vessel_db,
        pulsed_call_dbfs=call_db,
        whistle_dbfs=whistle_db,
        click_hf_dbfs=p_click,
        snr_call_over_vessel_db=snr_call_vessel,
        spectral_flatness_whistle=flatness,
        crest_factor_hf=click_crest,
        vessel_masked=masked,
        dominant_unit=dom,
    )


def analyze_orca_stream(
    signal: np.ndarray,
    sample_rate_hz: int,
    *,
    win_sec: float = 0.10,
    hop_sec: float = 0.05,
    noise_percentile: float = 25.0,
    snr_trigger_db: float = 6.0,
    click_crest_min: float = 12.0,
    click_snr_min_db: float = 3.0,
    whistle_flatness_max: float = 0.25,
) -> dict[str, Any]:
    """
    Adaptive noise-floor sliding-window detector for real-world hydrophone streams.
    Uses each clip's own `noise_percentile` (default P25) per band as baseline floor.
    """
    x = np.asarray(signal, dtype=np.float64).ravel()
    win_n = max(256, int(round(win_sec * sample_rate_hz)))
    hop_n = max(128, int(round(hop_sec * sample_rate_hz)))
    if x.size < win_n:
        raise ValueError(f"Signal too short ({x.size} samples) for window {win_n}.")

    frames: list[OrcaUnitSummary] = []
    for start in range(0, x.size - win_n + 1, hop_n):
        frames.append(analyze_orca_window(x[start : start + win_n], sample_rate_hz))

    v_arr = np.array([f.vessel_dbfs for f in frames], dtype=np.float64)
    c_arr = np.array([f.pulsed_call_dbfs for f in frames], dtype=np.float64)
    w_arr = np.array([f.whistle_dbfs for f in frames], dtype=np.float64)
    fl_arr = np.array([f.spectral_flatness_whistle for f in frames], dtype=np.float64)
    has_hf = all(f.click_hf_dbfs is not None and f.crest_factor_hf is not None for f in frames)

    v_floor = float(np.percentile(v_arr, noise_percentile))
    c_floor = float(np.percentile(c_arr, noise_percentile))
    w_floor = float(np.percentile(w_arr, noise_percentile))
    k_floor = float(np.percentile([f.click_hf_dbfs for f in frames], noise_percentile)) if has_hf else None

    labels: list[str] = []
    for f in frames:
        v_snr = f.vessel_dbfs - v_floor
        c_snr = f.pulsed_call_dbfs - c_floor
        w_snr = f.whistle_dbfs - w_floor
        k_snr = (f.click_hf_dbfs - k_floor) if (has_hf and k_floor is not None and f.click_hf_dbfs is not None) else -99.0
        crest = f.crest_factor_hf if (has_hf and f.crest_factor_hf is not None) else 0.0

        if has_hf and ((crest >= click_crest_min and k_snr >= click_snr_min_db) or crest >= 18.0):
            labels.append("ECHOLOCATION_CLICK")
        elif w_snr >= snr_trigger_db and f.spectral_flatness_whistle <= whistle_flatness_max:
            labels.append("WHISTLE")
        elif c_snr >= snr_trigger_db:
            labels.append("PULSED_CALL")
        elif v_snr >= snr_trigger_db and c_snr < 3.0:
            labels.append("VESSEL_MASKED")
        else:
            labels.append("AMBIENT")

    # Run-length compress into discrete events
    events: list[list[Any]] = []
    cur, run_len = labels[0], 1
    hop_ms = round(hop_n / sample_rate_hz * 1000.0, 1)
    for lbl in labels[1:]:
        if lbl == cur:
            run_len += 1
        else:
            events.append([cur, round(run_len * hop_ms, 1)])
            cur, run_len = lbl, 1
    events.append([cur, round(run_len * hop_ms, 1)])

    tokens = [e[0] for e in events]
    return {
        "n_windows": len(frames),
        "hop_ms": hop_ms,
        "noise_floors_dbfs": {
            "vessel_p25": round(v_floor, 2),
            "pulsed_call_p25": round(c_floor, 2),
            "whistle_p25": round(w_floor, 2),
            "click_hf_p25": round(k_floor, 2) if k_floor is not None else None,
        },
        "window_unit_counts": dict(Counter(labels)),
        "rle_event_counts": dict(Counter(tokens)),
        "n_rle_events": len(events),
        "tokens": tokens,
        "events": events,
    }
