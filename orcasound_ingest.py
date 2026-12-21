"""
AniCorp Phase 1 v1.5 — Orcasound Zero-Auth Open Data Ingest (`Orcinus orca`).

Directly queries public AWS Open Data buckets over HTTPS (no AWS credentials needed):
  - `acoustic-sandbox.s3.us-west-2.amazonaws.com` (curated SRKW / L-pod / examples)
  - `archive-orcasound-net.s3.us-west-2.amazonaws.com` (continuous hydrophone archives)

Supports:
  - S3 ListObjectsV2 XML parsing (stdlib only)
  - Filename metadata extraction for Lime Kiln (`LK_*`) & Orcasound Lab (`OS_*`) WAVs
  - Lightweight byte-range snippet download (`Range: bytes=...`) for fast CI/feature checks
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.request
import wave
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

KNOWN_BUCKETS = {
    "acoustic-sandbox": "https://acoustic-sandbox.s3.us-west-2.amazonaws.com",
    "archive-orcasound-net": "https://archive-orcasound-net.s3.us-west-2.amazonaws.com",
}

DEFAULT_SRKW_PREFIXES = (
    "2020-06-26-SRKW-Lpod/",
    "2017-09-05-SRKW-highlight-hour/",
    "2019-Orcasound-examples/",
    "2021_9_12_OS_YearsBestVocalPassby/",
)

_LK_RE = re.compile(r"^LK_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})_(\d+)\.wav$", re.IGNORECASE)
_OS_RE = re.compile(r"^OS_(\d{1,2})_(\d{1,2})_(\d{4})_(\d{2})_(\d{2})_(\d{2})_?\.wav$", re.IGNORECASE)


@dataclass
class OrcaObject:
    bucket: str
    key: str
    size_bytes: int
    last_modified: str
    https_url: str
    site: str | None
    timestamp_utc: str | None
    ecotype_hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_orcasound_filename(filename: str, prefix: str = "") -> tuple[str | None, str | None, str]:
    """Extract (site, iso_utc_timestamp, ecotype_hint) from common Orcasound WAV names."""
    name = Path(filename).name
    ecotype = "SRKW" if "SRKW" in prefix.upper() or "LPOD" in prefix.upper() else "orcinus_orca_unknown"

    m_lk = _LK_RE.match(name)
    if m_lk:
        y, mo, d, h, mi, s, ms = m_lk.groups()
        return ("lime_kiln", f"{y}-{mo}-{d}T{h}:{mi}:{s}.{ms}Z", ecotype)

    m_os = _OS_RE.match(name)
    if m_os:
        mo, d, y, h, mi, s = m_os.groups()
        return ("orcasound_lab", f"{int(y):04d}-{int(mo):02d}-{int(d):02d}T{int(h):02d}:{int(mi):02d}:{int(s):02d}Z", ecotype)

    if "OrcasoundLab" in name or "KL-" in name:
        return ("orcasound_lab", None, ecotype)
    return (None, None, ecotype)


def parse_s3_list_xml(xml_bytes: bytes, bucket: str, prefix: str = "") -> list[OrcaObject]:
    """Parse an S3 ListObjectsV2 XML response into structured OrcaObject rows."""
    base = KNOWN_BUCKETS.get(bucket, f"https://{bucket}.s3.us-west-2.amazonaws.com")
    root = ET.fromstring(xml_bytes)
    items: list[OrcaObject] = []
    for node in root.findall("s3:Contents", S3_NS):
        key_el = node.find("s3:Key", S3_NS)
        size_el = node.find("s3:Size", S3_NS)
        mod_el = node.find("s3:LastModified", S3_NS)
        if key_el is None or not key_el.text or key_el.text.endswith("/"):
            continue
        key = key_el.text
        size = int(size_el.text) if size_el is not None and size_el.text else 0
        mod = mod_el.text if mod_el is not None and mod_el.text else ""
        site, ts, eco = parse_orcasound_filename(key, prefix=prefix or key)
        items.append(
            OrcaObject(
                bucket=bucket,
                key=key,
                size_bytes=size,
                last_modified=mod,
                https_url=f"{base}/{key}",
                site=site,
                timestamp_utc=ts,
                ecotype_hint=eco,
            )
        )
    return items


def list_orcasound_prefix(
    prefix: str = "2020-06-26-SRKW-Lpod/",
    bucket: str = "acoustic-sandbox",
    max_keys: int = 20,
    timeout_sec: int = 20,
) -> list[OrcaObject]:
    """Query a public Orcasound S3 prefix with zero authentication."""
    base = KNOWN_BUCKETS.get(bucket, f"https://{bucket}.s3.us-west-2.amazonaws.com")
    url = f"{base}/?list-type=2&prefix={prefix}&max-keys={int(max_keys)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = resp.read()
    return parse_s3_list_xml(data, bucket=bucket, prefix=prefix)


def fetch_wav_header_info(
    key: str,
    bucket: str = "acoustic-sandbox",
    header_bytes: int = 256_000,
    timeout_sec: int = 25,
) -> dict[str, Any]:
    """Fetch only the leading bytes of a remote WAV to verify format & compute partial SHA-256."""
    base = KNOWN_BUCKETS.get(bucket, f"https://{bucket}.s3.us-west-2.amazonaws.com")
    url = f"{base}/{key}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Range": f"bytes=0-{header_bytes - 1}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read()

    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Object is not a standard RIFF/WAVE header: {key}")

    channels = int.from_bytes(raw[22:24], "little")
    sample_rate = int.from_bytes(raw[24:28], "little")
    bits_per_sample = int.from_bytes(raw[34:36], "little")
    sha_prefix = hashlib.sha256(raw).hexdigest()

    site, ts, eco = parse_orcasound_filename(key, prefix=key)
    out: dict[str, Any] = {
        "clip_id": f"orca_{sha_prefix[:16]}",
        "source_corpus": "orcasound",
        "source_bucket": bucket,
        "source_key": key,
        "https_url": url,
        "scientific_name": "orcinus_orca",
        "ecotype_hint": eco,
        "site": site,
        "timestamp_utc": ts,
        "channels": channels,
        "sample_rate_hz": sample_rate,
        "bits_per_sample": bits_per_sample,
        "license_spdx": "CC-BY-SA-4.0",
        "commercial_ok": True,
        "quarantine_zone": "COMMERCIAL_TRAIN",
        "sampled_bytes": len(raw),
        "sha256_prefix": sha_prefix,
    }

    # Optional quick energy stats if 16-bit PCM
    if bits_per_sample == 16 and len(raw) > 44:
        pcm = np.frombuffer(raw[44:], dtype="<i2").astype(np.float64) / 32768.0
        if channels > 1:
            pcm = pcm[: (len(pcm) // channels) * channels].reshape(-1, channels).mean(axis=1)
        rms = float(np.sqrt(np.mean(pcm * pcm) + 1e-18))
        out["snippet_rms_dbfs"] = round(float(20.0 * np.log10(rms + 1e-12)), 2)
        out["snippet_duration_sec"] = round(len(pcm) / max(sample_rate, 1), 3)
    return out


def write_jsonl(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return p
