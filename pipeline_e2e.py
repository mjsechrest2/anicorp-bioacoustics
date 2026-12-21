"""
AniCorp Phase 1 v1.1 — End-to-End Inference-to-Gloss Pipeline.
Connects:
  1. Sub-band acoustic trigger (48 kHz / 16-bit)
  2. Calibrated temperature scaling + conformal abstention gate
  3. anicorp_gloss_v1 JSON builder + runtime policy validator
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional
import numpy as np

from acoustic_trigger import detect_subband_trigger
from calibration import decide_with_abstention
from gloss_validator import CANONICAL_TEMPLATES, validate_gloss_payload

CLASS_TO_TAG = {
    0: "CANINE.CONTACT_GREETING",
    1: "CANINE.PLAY_SOLICIT",
    2: "CANINE.ALARM_INTRUDER",
    3: "CANINE.AGONISTIC_WARNING",
}


def process_event(
    frame_48k: np.ndarray,
    logits_4cls: np.ndarray,
    temperature: float,
    q_hat: float,
    recording_uri: str,
    start_ms: int,
    end_ms: int,
    snr_db: float,
    ood_score: float,
    mahalanobis_dist: float = 0.0,
    species_taxon: str = "canis_lupus_familiaris",
    caller_id: Optional[str] = None,
    missing_modalities: Optional[list[str]] = None,
    noise_floor_db: Optional[dict[str, float]] = None,
    inter_rater_kappa: Optional[float] = 0.82,
    epistemic_default_band: str = "B2",
) -> dict[str, Any]:
    """Run one audio window end-to-end and return a policy-validated anicorp_gloss_v1 record."""
    triggers = detect_subband_trigger(frame_48k, sr_hz=48000, noise_floor_db=noise_floor_db)
    any_triggered = any(triggers.values())

    dec = decide_with_abstention(
        logits_1d=logits_4cls,
        temperature=temperature,
        q_hat=q_hat,
        mahalanobis_dist=mahalanobis_dist,
        alarm_class_idx=2,
    )

    # Hard policy: force B0 if no sub-band trigger, high OOD, or calibration gate abstained
    abstain_reason: Optional[str] = None
    if not any_triggered:
        abstain_reason = "LOW_SNR"
    elif ood_score >= 0.60:
        abstain_reason = "OOD_ACOUSTICS"
    elif dec.abstained:
        if dec.reason and dec.reason.startswith("LOW_CLASSIFIER_CONF"):
            abstain_reason = "LOW_CLASSIFIER_CONF"
        elif dec.reason and dec.reason.startswith("HIGH_ENTROPY"):
            abstain_reason = "HIGH_ENTROPY"
        elif dec.reason and dec.reason.startswith("CONFORMAL_SET_INVALID"):
            abstain_reason = "CONFORMAL_SET_INVALID"
        else:
            abstain_reason = "OOD_ACOUSTICS"

    if abstain_reason is not None or dec.predicted_class is None:
        band = "B0"
        val_basis = "NONE"
        primary_tag = "ABSTAIN.UNINTERPRETABLE"
        valence = "NEUTRAL_OR_UNKNOWN"
        arousal = "UNKNOWN"
    else:
        band = epistemic_default_band
        val_basis = "PLAYBACK_VALIDATED" if band == "B3" else "OBSERVATIONAL_CORRELATION"
        primary_tag = CLASS_TO_TAG[dec.predicted_class]
        valence = "POSITIVE_CORRELATE" if dec.predicted_class in (0, 1) else "NEGATIVE_CORRELATE"
        arousal = "HIGH" if dec.predicted_class in (1, 2, 3) else "MODERATE"

    tpl_id, tpl_text = CANONICAL_TEMPLATES[primary_tag]
    payload: dict[str, Any] = {
        "schema_version": "anicorp_gloss_v1",
        "record_id": str(uuid.uuid4()),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "signal_layer": {
            "recording_uri": recording_uri,
            "species_taxon": species_taxon,
            "start_ms": int(start_ms),
            "end_ms": int(end_ms),
            "snr_db": round(float(snr_db), 2),
            "acoustic_unit_ids": [k for k, v in triggers.items() if v] or ["NO_TRIGGER"],
            "sequence_pattern": "-".join([k.split("_")[0] for k, v in triggers.items() if v]) or "SIL",
            "classifier_confidence": round(dec.max_prob, 4),
            "ood_score": round(float(ood_score), 4),
        },
        "epistemic_band": {
            "band": band,
            "validation_basis": val_basis,
            "inter_rater_kappa": inter_rater_kappa,
            "cross_caller_generalized": band in ("B2", "B3"),
            "abstention_reason": abstain_reason,
        },
        "analyst_gloss_layer": {
            "primary_tag": primary_tag,
            "secondary_tags": [],
            "valence_axis": valence,
            "arousal_axis": arousal,
            "analyst_inferred_brackets": [] if band == "B0" else ["Verify observed posture/context."],
        },
        "pragmatic_context_layer": {
            "caller_id": caller_id,
            "receiver_candidate_id": None,
            "conversational_turn_state": "ISOLATED",
            "ecological_context": "UNKNOWN",
            "missing_modalities": missing_modalities or ["VIDEO_POSTURE"],
        },
        "rendered_template": {
            "template_id": tpl_id,
            "text": tpl_text,
            "contains_first_person": False,
            "contains_quotes": False,
            "contains_tense_projection": False,
        },
    }

    errs = validate_gloss_payload(payload)
    if errs:
        raise ValueError(f"Generated payload failed policy validator: {errs}")
    return payload
