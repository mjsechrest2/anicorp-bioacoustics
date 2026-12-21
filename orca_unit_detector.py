"""
Project Echo v2.0 — Orca (Orcinus orca) Acoustic Unit Detector & Noise Gate.

DSP bands grounded in Veirs et al. (2016), Bergler et al. (2019), and Au et al. (2004):
  - VESSEL_NOISE       (20 – 800 Hz)        ship cavitation peak rejection (<800 Hz)
  - PULSED_CALL        (800 – 10,000 Hz)    SRKW discrete S-call harmonics / sidebands
  - WHISTLE            (4,000 – 16,000 Hz)  narrowband tonal FM contours
  - ECHOLOCATION_CLICK (12,000 – 45,000 Hz) broadband transient clicks (sr >= 96 kHz)
"""
from __future__ import annotations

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
    """Classify a mono hydrophone window into dominant Orca unit or vessel-masked."""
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
