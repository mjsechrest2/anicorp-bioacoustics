"""
AniCorp Phase 1 v1.2 — CatMeows (Zenodo 4008297) Filename Parser & Manifest Row Builder.
Official CatMeows filename format: C_NNNNN_BB_SS_OOOOO_RXX.wav
  C     : Context (B = brushing, F = waiting for food, I = isolation)
  NNNNN : Cat unique ID
  BB    : Breed (MC = Maine Coon, EU = European Shorthair)
  SS    : Sex (FI = female intact, FN = female neutered, MI = male intact, MN = male neutered)
  OOOOO : Owner unique ID
  R     : Recording session number
  XX    : Vocalization counter within session
License: CC-BY-4.0 (note: non-commercial attribution per Zenodo record 4008297; check commercial clause).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

CATMEOWS_RE = re.compile(
    r"^(?P<ctx>[BFI])_(?P<cat_id>[A-Za-z0-9]+)_(?P<breed>MC|EU)_(?P<sex>FI|FN|MI|MN)_(?P<owner_id>[A-Za-z0-9]+)_(?P<session>\d)(?P<counter>\d{2})\.wav$",
    re.IGNORECASE,
)

CONTEXT_TO_GLOSS = {
    "B": ("FELINE.AFFILIATIVE_SOLICIT", "RESOURCE_PRESENT", "brushing"),
    "F": ("FELINE.DEMAND_RESOURCE_CANDIDATE", "RESOURCE_PRESENT", "waiting_for_food"),
    "I": ("FELINE.DISTRESS_PAIN_CANDIDATE", "ISOLATION", "isolation"),
}

BREED_MAP = {"MC": "Maine Coon", "EU": "European Shorthair"}


@dataclass
class CatMeowsRow:
    clip_id: str
    recording_id: str
    source_corpus: str
    source_record_id: str
    scientific_name: str
    individual_id: str
    recordist_id: str
    breed: str
    sex: str
    context_code: str
    context_name: str
    ecological_context: str
    candidate_gloss_tag: str
    sample_rate_hz: int
    license_spdx: str
    quarantine_zone: str
    bandwidth_caveat: str

    def to_dict(self) -> dict:
        return asdict(self)


def parse_catmeows_filename(filename: str, sample_rate_hz: int = 8000) -> Optional[CatMeowsRow]:
    name = Path(filename).name
    m = CATMEOWS_RE.match(name)
    if not m:
        return None
    ctx = m.group("ctx").upper()
    tag, eco, ctx_name = CONTEXT_TO_GLOSS[ctx]
    cat_id = m.group("cat_id").upper()
    owner_id = m.group("owner_id").upper()
    session = m.group("session")
    rec_id = f"catmeows_{cat_id}_{owner_id}_s{session}"
    clip_hash = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    return CatMeowsRow(
        clip_id=f"cm_{clip_hash}",
        recording_id=rec_id,
        source_corpus="catmeows_zenodo_4008297",
        source_record_id=name,
        scientific_name="Felis catus",
        individual_id=f"cat_{cat_id}",
        recordist_id=f"owner_{owner_id}",
        breed=BREED_MAP[m.group("breed").upper()],
        sex=m.group("sex").upper(),
        context_code=ctx,
        context_name=ctx_name,
        ecological_context=eco,
        candidate_gloss_tag=tag,
        sample_rate_hz=sample_rate_hz,
        license_spdx="CC-BY-4.0",
        quarantine_zone="EVAL_ONLY_NC",
        bandwidth_caveat="8 kHz Bluetooth headset (0-4 kHz bandwidth); drops higher harmonics.",
    )
