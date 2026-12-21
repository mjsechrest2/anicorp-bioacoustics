"""
AniCorp Phase 1 — DuckDB/Parquet Bioacoustic Manifest & 4-Axis Leakage-Free Splitter.
Implements SPDX license quarantine, SHA-256 deterministic group splits at recording_id level,
and 96 kHz / 16-bit mono FLAC vs. WAV storage & AWS S3 egress cost calculation.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Optional

try:
    import duckdb
except ImportError:
    duckdb = None  # Allows pure-Python cost/license helpers when duckdb is absent

COMMERCIAL_SPDX_ALLOWLIST = frozenset({
    "CC0-1.0", "PD", "CC-BY-4.0", "CC-BY-3.0", "CC-BY-SA-4.0", "MIT", "Apache-2.0"
})
ACADEMIC_ONLY_CORPORA = frozenset({"watkins", "beans_next", "roots"})

MANIFEST_DDL = """
CREATE TABLE IF NOT EXISTS bioacoustic_manifest (
    clip_id               VARCHAR   PRIMARY KEY,
    recording_id          VARCHAR   NOT NULL,
    source_corpus         VARCHAR   NOT NULL,
    source_record_id      VARCHAR   NOT NULL,
    source_uri            VARCHAR   NOT NULL,
    sha256_audio          VARCHAR   NOT NULL CHECK (length(sha256_audio) = 64),
    byte_offset           BIGINT    CHECK (byte_offset >= 0),
    byte_length           BIGINT    NOT NULL CHECK (byte_length > 0),

    codec                 VARCHAR   NOT NULL CHECK (codec IN ('pcm_s16le','pcm_s24le','flac','wav')),
    sample_rate_hz        INTEGER   NOT NULL CHECK (sample_rate_hz > 0),
    bit_depth             SMALLINT  NOT NULL CHECK (bit_depth IN (16, 24, 32)),
    channels              SMALLINT  NOT NULL CHECK (channels >= 1),
    duration_s            DOUBLE    NOT NULL CHECK (duration_s > 0),

    begin_time_s          DOUBLE    NOT NULL CHECK (begin_time_s >= 0),
    end_time_s            DOUBLE    NOT NULL CHECK (end_time_s > begin_time_s),
    low_freq_hz           DOUBLE    CHECK (low_freq_hz >= 0),
    high_freq_hz          DOUBLE    CHECK (high_freq_hz IS NULL OR high_freq_hz <= sample_rate_hz / 2.0),

    taxon_group           VARCHAR   NOT NULL,
    scientific_name       VARCHAR,
    id_questioned         BOOLEAN   NOT NULL DEFAULT FALSE,
    individual_id         VARCHAR,
    social_unit_or_clan   VARCHAR,
    site_id               VARCHAR   NOT NULL,
    site_lat              DOUBLE    CHECK (site_lat BETWEEN -90.0 AND 90.0),
    site_lon              DOUBLE    CHECK (site_lon BETWEEN -180.0 AND 180.0),
    utc_timestamp         TIMESTAMPTZ,
    season_year_bucket    VARCHAR,
    recordist_id          VARCHAR   NOT NULL,
    hardware_chain        VARCHAR,
    playback_used         BOOLEAN,
    animal_seen           BOOLEAN,
    background_species    VARCHAR[],

    label_raw             VARCHAR,
    label_taxonomy_uri    VARCHAR,
    label_tier            SMALLINT  CHECK (label_tier IN (1, 2, 3, 4)),
    annotation_source     VARCHAR   NOT NULL CHECK (annotation_source IN ('expert_manual','whombat_reviewed','auto_detector','llm_synth','synthetic_mix')),
    annotator_ids         VARCHAR[],
    raw_votes_json        JSON,
    agreement_score       DOUBLE    CHECK (agreement_score BETWEEN -1.0 AND 1.0),
    gold_eval_eligible    BOOLEAN   NOT NULL DEFAULT FALSE,

    license_spdx          VARCHAR   NOT NULL,
    commercial_ok         BOOLEAN   NOT NULL,
    share_alike_required  BOOLEAN   NOT NULL DEFAULT FALSE,
    no_derivatives        BOOLEAN   NOT NULL DEFAULT FALSE,
    attribution_string    VARCHAR   NOT NULL,
    quarantine_zone       VARCHAR   NOT NULL CHECK (quarantine_zone IN ('COMMERCIAL_TRAIN','EVAL_ONLY_NC','ACADEMIC_WALL','REJECTED')),

    split_id_disjoint     VARCHAR   CHECK (split_id_disjoint IN ('train','val','test','excluded')),
    split_site_disjoint   VARCHAR   CHECK (split_site_disjoint IN ('train','val','test','excluded')),
    split_time_disjoint   VARCHAR   CHECK (split_time_disjoint IN ('train','val','test','excluded')),
    split_taxon_disjoint  VARCHAR   CHECK (split_taxon_disjoint IN ('train','val','test','excluded')),
    split_manifest_ver    VARCHAR   NOT NULL
);
"""


def classify_quarantine(source_corpus: str, license_spdx: str) -> tuple[bool, str]:
    """Return (commercial_ok, quarantine_zone) strictly enforcing SPDX allowlist."""
    corpus = source_corpus.lower()
    spdx = license_spdx.strip()
    if corpus in ACADEMIC_ONLY_CORPORA or "WHOI-NONCOMM" in spdx:
        return False, "ACADEMIC_WALL"
    if "-NC" in spdx or "-ND" in spdx:
        return False, "EVAL_ONLY_NC"
    if spdx in COMMERCIAL_SPDX_ALLOWLIST:
        return True, "COMMERCIAL_TRAIN"
    return False, "REJECTED"


def deterministic_fold(key: str, k: int = 5) -> int:
    """Deterministic SHA-256 hash bucket into [0, k)."""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % k


def assign_4axis_splits(con, k: int = 5, test_fold: int = 0, val_fold: int = 1) -> dict[str, int]:
    """
    Partition rows strictly at recording_id level BEFORE windowing/augmentation.
    Asserts zero train/test overlap across individual_id, site_id, recordist_id,
    season_year_bucket, and scientific_name.
    """
    def role(fold: int) -> str:
        if fold == test_fold:
            return "test"
        if fold == val_fold:
            return "val"
        return "train"

    rows = con.execute("""
        SELECT
            recording_id,
            COALESCE(individual_id, 'UNK_ID_' || recording_id),
            site_id || '|' || recordist_id,
            COALESCE(season_year_bucket, 'UNK_TIME'),
            COALESCE(scientific_name, taxon_group),
            COALESCE(playback_used, FALSE),
            COALESCE(id_questioned, FALSE)
        FROM bioacoustic_manifest
    """).fetchall()

    updates = []
    for rec_id, id_k, site_k, time_k, tax_k, playback, id_q in rows:
        clean_eval = (not playback) and (not id_q)
        updates.append((
            role(deterministic_fold(id_k, k)) if clean_eval else "train",
            role(deterministic_fold(site_k, k)) if clean_eval else "train",
            role(deterministic_fold(time_k, k)) if clean_eval else "train",
            role(deterministic_fold(tax_k, k)) if clean_eval else "train",
            rec_id,
        ))

    con.executemany("""
        UPDATE bioacoustic_manifest
        SET split_id_disjoint    = ?,
            split_site_disjoint  = ?,
            split_time_disjoint  = ?,
            split_taxon_disjoint = ?
        WHERE recording_id = ?
    """, updates)

    # Hard zero-leakage assertions
    checks = [
        ("split_id_disjoint", "individual_id"),
        ("split_site_disjoint", "site_id"),
        ("split_site_disjoint", "recordist_id"),
        ("split_time_disjoint", "season_year_bucket"),
        ("split_taxon_disjoint", "scientific_name"),
    ]
    for split_col, entity_col in checks:
        leak = con.execute(f"""
            SELECT COUNT(*) FROM (
                SELECT {entity_col}
                FROM bioacoustic_manifest
                WHERE {entity_col} IS NOT NULL AND {split_col} IN ('train', 'test')
                GROUP BY {entity_col}
                HAVING COUNT(DISTINCT {split_col}) > 1
            )
        """).fetchone()[0]
        if leak != 0:
            raise AssertionError(f"FATAL LEAKAGE: {leak} overlapping {entity_col} values in {split_col}")

    return {
        "rows_updated": len(updates),
        "test_rows_id_disjoint": con.execute("SELECT COUNT(*) FROM bioacoustic_manifest WHERE split_id_disjoint='test'").fetchone()[0],
        "test_rows_site_disjoint": con.execute("SELECT COUNT(*) FROM bioacoustic_manifest WHERE split_site_disjoint='test'").fetchone()[0],
    }


def estimate_storage_cost_usd(
    raw_wav_tb: float = 1.0,
    flac_ratio: float = 0.65,
    months: int = 1,
    internet_egress_runs: int = 1,
) -> dict[str, float]:
    """AWS S3 US-East-1 cost model for 96 kHz / 16-bit mono audio."""
    gb = raw_wav_tb * 1000.0 * flac_ratio
    hours = (raw_wav_tb * 1000.0) / 0.6912  # 192 KB/s = 0.6912 GB/hr
    s3_std = gb * 0.023 * months
    glacier = gb * 0.00099 * months
    egress = max(0.0, internet_egress_runs * gb - 100.0) * 0.09
    return {
        "audio_hours": round(hours, 2),
        "stored_gb": round(gb, 2),
        "s3_standard_usd": round(s3_std, 2),
        "glacier_deep_archive_usd": round(glacier, 2),
        "internet_egress_usd": round(egress, 2),
    }


def init_db(path: str = ":memory:"):
    if duckdb is None:
        raise RuntimeError("duckdb is required for init_db(); run `pip install duckdb`.")
    con = duckdb.connect(path)
    con.execute(MANIFEST_DDL)
    return con
