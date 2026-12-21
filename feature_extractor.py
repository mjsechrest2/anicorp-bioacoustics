"""
AniCorp Phase 1 v1.2 — Pure-NumPy Acoustic Feature Extractor (Affective Marker Matrix).
Extracts f0 (autocorrelation), duration, RMS dBFS, spectral centroid, spectral tilt,
HNR proxy (from peak normalized autocorrelation), and zero-crossing rate from raw PCM audio.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import wave
import numpy as np


@dataclass
class AcousticFeatures:
    duration_s: float
    sample_rate_hz: int
    rms_dbfs: float
    f0_hz: float
    spectral_centroid_hz: float
    spectral_tilt_db_per_oct: float
    hnr_proxy_db: float
    zcr: float
    clipped_fraction: float

    def to_dict(self) -> dict:
        return asdict(self)


def load_wav_mono(path: str) -> tuple[np.ndarray, int]:
    """Read 16-bit or 24-bit PCM WAV as float64 mono in [-1.0, 1.0]."""
    with wave.open(path, "rb") as wf:
        n_ch = wf.getnchannels()
        sr = wf.getframerate()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth} bytes (expected 1 or 2).")

    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    return data, sr


def estimate_f0_and_hnr(
    sig: np.ndarray,
    sr_hz: int,
    fmin_hz: float = 50.0,
    fmax_hz: float = 2000.0,
) -> tuple[float, float]:
    """Autocorrelation f0 estimator and HNR proxy: 10*log10(r_max / (1 - r_max))."""
    x = sig - np.mean(sig)
    if len(x) < 16 or np.max(np.abs(x)) < 1e-8:
        return 0.0, -20.0
    n = 1 << int(np.ceil(np.log2(2 * len(x))))
    X = np.fft.rfft(x, n=n)
    ac = np.fft.irfft(X * np.conj(X), n=n)[: len(x)]
    if ac[0] <= 1e-12:
        return 0.0, -20.0
    ac /= ac[0]

    lag_min = max(1, int(sr_hz / fmax_hz))
    lag_max = min(len(ac) - 1, int(sr_hz / fmin_hz))
    if lag_max <= lag_min:
        return 0.0, -20.0
    peak_lag = int(np.argmax(ac[lag_min : lag_max + 1])) + lag_min
    r_max = float(np.clip(ac[peak_lag], 1e-6, 1.0 - 1e-6))
    f0 = float(sr_hz / peak_lag)
    hnr = float(10.0 * np.log10(r_max / (1.0 - r_max)))
    return f0, hnr


def extract_features(sig: np.ndarray, sr_hz: int) -> AcousticFeatures:
    if len(sig) == 0:
        raise ValueError("Empty audio signal.")
    x = np.asarray(sig, dtype=np.float64)
    dur = float(len(x) / sr_hz)
    rms = float(np.sqrt(np.mean(x ** 2)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-9)))
    clipped = float(np.mean(np.abs(x) >= 0.999))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))

    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr_hz)
    spec_sum = float(np.sum(spec))
    centroid = float(np.sum(freqs * spec) / spec_sum) if spec_sum > 1e-12 else 0.0

    # Spectral tilt (linear slope of dB magnitude vs. log2(freq) between 100 Hz and Nyquist)
    mask = (freqs >= 100.0) & (spec > 1e-12)
    if np.sum(mask) >= 4:
        lx = np.log2(freqs[mask])
        ly = 20.0 * np.log10(spec[mask])
        tilt = float(np.polyfit(lx, ly, 1)[0])
    else:
        tilt = 0.0

    f0, hnr = estimate_f0_and_hnr(x, sr_hz)
    return AcousticFeatures(
        duration_s=round(dur, 4),
        sample_rate_hz=int(sr_hz),
        rms_dbfs=round(rms_dbfs, 2),
        f0_hz=round(f0, 2),
        spectral_centroid_hz=round(centroid, 2),
        spectral_tilt_db_per_oct=round(tilt, 2),
        hnr_proxy_db=round(hnr, 2),
        zcr=round(zcr, 4),
        clipped_fraction=round(clipped, 6),
    )
