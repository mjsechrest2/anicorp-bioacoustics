"""
Project Echo v2.1 — Verified Open-Source Orca Dataset Registry & Playback Safety Gate.

All datasets listed here are grounded in Echo's 10-agent literature review
(`docs/echo_literature_review.md`). Playback safety gate enforces NMFS MMPA/ESA
thresholds as a hard software barrier — Project Echo does NOT emit unpermitted
underwater acoustic playback.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class OrcaDatasetRecord:
    dataset_id: str
    title: str
    ecotypes: str
    scale: str
    sample_rate_hz: str
    license_spdx: str
    commercial_ok: bool
    access_url: str
    doi: str | None
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ORCA_OPEN_DATASETS: tuple[OrcaDatasetRecord, ...] = (
    OrcaDatasetRecord(
        dataset_id="orcasound_s3",
        title="Orcasound AWS Open Data (acoustic-sandbox & archive-orcasound-net)",
        ecotypes="SRKW (J/K/L pods), Bigg's",
        scale="Continuous S3 archive (zero-auth HTTPS)",
        sample_rate_hz="44100-250000",
        license_spdx="CC-BY-SA-4.0",
        commercial_ok=True,
        access_url="https://registry.opendata.aws/orcasound/",
        doi=None,
        notes="Live-verified LK_20200627_010059_960.wav @ 250 kHz via orcasound_ingest.py.",
    ),
    OrcaDatasetRecord(
        dataset_id="dalhousie_2025",
        title="Dalhousie Orca/Non-Orca Benchmark (2025)",
        ecotypes="SRKW vs humpback vs ambient",
        scale="9,600 x 3s clips (8.0 h, 3.5 GB)",
        sample_rate_hz="64000",
        license_spdx="CC-BY-4.0",
        commercial_ok=True,
        access_url="https://zenodo.org/records/15390884",
        doi="10.5281/zenodo.15390884",
        notes="Data CC BY 4.0; accompanying code MIT.",
    ),
    OrcaDatasetRecord(
        dataset_id="dclde_2027_hallo",
        title="DCLDE 2027 (ex-2026) / HALLO / Palmer et al. (2025)",
        ecotypes="Resident, Bigg's/Transient, Offshore (AK/BC/WA)",
        scale=">225,000 boxes, 1.6 TB (23 sites, 2013-2023)",
        sample_rate_hz="48000/96000",
        license_spdx="NOAA-PUBLIC",
        commercial_ok=True,
        access_url="https://www.dclde.org/challenges-and-data-sets",
        doi="10.25921/15ey-mh50",
        notes="Paper Sci. Data 12:1137 (doi:10.1038/s41597-025-05281-5, CC BY-NC-ND 4.0).",
    ),
    OrcaDatasetRecord(
        dataset_id="dori_srkw_hf",
        title="DORI-SRKW Hugging Face Collection",
        ecotypes="SRKW (Orcasound, ONC, OOI)",
        scale="Multi-corpus HF audio datasets",
        sample_rate_hz="varies",
        license_spdx="CHECK_HF_CARD",
        commercial_ok=False,
        access_url="https://huggingface.co/DORI-SRKW",
        doi=None,
        notes="Verify per-dataset license tag on Hugging Face before commercial redistribution.",
    ),
    OrcaDatasetRecord(
        dataset_id="wellard_2020_type_c",
        title="Ross Sea Antarctic Type C Killer Whale Calls (Wellard et al. 2020)",
        ecotypes="Antarctic Type C",
        scale="28 call types, 9 encounters",
        sample_rate_hz="varies",
        license_spdx="DRYAD-OPEN",
        commercial_ok=True,
        access_url="https://datadryad.org/dataset/doi:10.5061/dryad.37pvmcvfr",
        doi="10.5061/dryad.37pvmcvfr",
        notes="RSOS paper doi:10.1098/rsos.191228.",
    ),
    OrcaDatasetRecord(
        dataset_id="schucker_2023_norway",
        title="Northern Norway Continuous Field Audio (Schucker et al. 2023)",
        ecotypes="Norwegian killer whale + humpback",
        scale="16 files, 7h 37m (62.8 GB)",
        sample_rate_hz="varies",
        license_spdx="ZENODO-OPEN",
        commercial_ok=True,
        access_url="https://zenodo.org/records/7657352",
        doi=None,
        notes="Cross-ecotype North Atlantic generalization archive.",
    ),
)


def evaluate_playback_gate(
    *,
    has_federal_permit: bool,
    source_level_db_re_1upa: float,
    signal_type: str = "continuous",
    verified_semantic_band: str = "B0",
) -> dict[str, Any]:
    """
    Hard software safety & compliance gate for any proposed Orca playback.
    Enforces NMFS MMPA Level B harassment thresholds:
      - continuous: 120 dB re 1 uPa RMS
      - impulsive/intermittent: 160 dB re 1 uPa RMS
    And requires verified epistemic band >= B3 (experimental playback basis).
    """
    limit_db = 120.0 if signal_type == "continuous" else 160.0
    reasons: list[str] = []
    if not has_federal_permit:
        reasons.append("NO_MMPA_ESA_PERMIT: Wild playback in US waters requires NMFS authorization.")
    if source_level_db_re_1upa >= limit_db:
        reasons.append(
            f"LEVEL_B_THRESHOLD_EXCEEDED: {source_level_db_re_1upa} dB >= {limit_db} dB ({signal_type})."
        )
    if verified_semantic_band not in {"B3"}:
        reasons.append(
            f"EPISTEMIC_BAND_INSUFFICIENT: band={verified_semantic_band}; playback requires B3 validation."
        )
    return {
        "allowed": len(reasons) == 0,
        "limit_db_re_1upa": limit_db,
        "signal_type": signal_type,
        "reasons": reasons,
    }
