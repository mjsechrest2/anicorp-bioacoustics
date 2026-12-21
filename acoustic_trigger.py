"""
AniCorp Phase 1 — Acoustic Sub-Band Wake Trigger & 200mm Tetrahedral TDoA Geometry.
Matches Dr. Elena Rostova's locked hardware/DSP spec:
- 48 kHz / 16-bit PCM continuous ring buffer (2.0 s pre-roll = 750 KiB for 4 ch)
- 4-band STFT trigger (20-120 Hz, 190-520 Hz, 500 Hz-8 kHz, 8-24 kHz)
- Regular 4-mic tetrahedral array (a = 200.0 mm) + GCC-PHAT delay estimator
"""
from __future__ import annotations

from typing import Optional
import numpy as np

# Regular tetrahedron centroid coordinates (mm), edge length a = 200.0 mm
TETRA_EDGE_MM = 200.0
_S = TETRA_EDGE_MM / (2.0 * np.sqrt(2.0))  # 70.710678 mm
TETRA_COORDS_MM = np.array([
    [+_S, +_S, +_S],  # CH1
    [+_S, -_S, -_S],  # CH2
    [-_S, +_S, -_S],  # CH3
    [-_S, -_S, +_S],  # CH4
], dtype=np.float64)

BANDS_HZ = {
    "A_low_purr_hive": (20.0, 120.0),
    "B_honeybee_ctrl": (190.0, 520.0),
    "C_core_vocal": (500.0, 8000.0),
    "D_harmonic_hiss": (8000.0, 24000.0),
}


def speed_of_sound_mps(temp_c: float = 20.0) -> float:
    return 331.3 + 0.606 * temp_c


def max_tdoa_samples(sr_hz: int = 96000, temp_c: float = 20.0) -> float:
    c = speed_of_sound_mps(temp_c)
    tau_s = (TETRA_EDGE_MM / 1000.0) / c
    return tau_s * sr_hz


def ring_buffer_bytes(sr_hz: int = 48000, channels: int = 4, bit_depth: int = 16, preroll_s: float = 2.0) -> int:
    bytes_per_sample = bit_depth // 8
    return int(round(sr_hz * channels * bytes_per_sample * preroll_s))


def gcc_phat_delay_samples(sig: np.ndarray, ref: np.ndarray, max_lag: Optional[int] = None) -> int:
    """Estimate signed delay (in samples) where sig lags ref using GCC-PHAT."""
    n = 1 << int(np.ceil(np.log2(len(sig) + len(ref) - 1)))
    S = np.fft.rfft(sig, n=n)
    R = np.fft.rfft(ref, n=n)
    cross = S * np.conj(R)
    denom = np.maximum(np.abs(cross), 1e-12)
    cc = np.fft.irfft(cross / denom, n=n)
    # Shift so lag 0 is centered
    cc = np.concatenate((cc[-(n // 2):], cc[: n // 2]))
    center = n // 2
    if max_lag is not None:
        lo = max(0, center - max_lag)
        hi = min(len(cc), center + max_lag + 1)
        idx = int(np.argmax(cc[lo:hi])) + lo
    else:
        idx = int(np.argmax(cc))
    return idx - center


def detect_subband_trigger(
    frame: np.ndarray,
    sr_hz: int = 48000,
    noise_floor_db: Optional[dict[str, float]] = None,
    snr_thresh_c_db: float = 6.0,
    snr_thresh_d_db: float = 8.0,
) -> dict[str, bool]:
    """Check one audio frame against Bands A-D energy gates."""
    freqs = np.fft.rfftfreq(len(frame), d=1.0 / sr_hz)
    mag2 = np.abs(np.fft.rfft(frame * np.hanning(len(frame)))) ** 2
    triggered: dict[str, bool] = {}
    for name, (f_lo, f_hi) in BANDS_HZ.items():
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(mask):
            triggered[name] = False
            continue
        band_db = 10.0 * np.log10(max(float(np.mean(mag2[mask])), 1e-18))
        floor_db = (noise_floor_db or {}).get(name, -60.0)
        thresh = snr_thresh_d_db if name == "D_harmonic_hiss" else snr_thresh_c_db
        triggered[name] = bool((band_db - floor_db) >= thresh)
    return triggered
