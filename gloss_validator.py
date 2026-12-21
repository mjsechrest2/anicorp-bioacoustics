"""
AniCorp Phase 1 — Runtime Validator for anicorp_gloss_v1.json.
Enforces zero first-person pronouns, zero mental-state projections, zero quotation marks,
hard B0 abstention on OOD/low-confidence signals, and locked controlled-vocabulary templates.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

BANNED_TOKEN_RE = re.compile(
    r"\b(I|I'm|I'll|I've|my|me|we|want|need|feel|think|love|hate|please)\b",
    re.IGNORECASE,
)
QUOTE_RE = re.compile(r'["\'“”‘’]')

ABSTAIN_TEXT = (
    "Uninterpretable signal (B0): no validated functional correlate for this acoustic input."
)

CANONICAL_TEMPLATES: dict[str, tuple[str, str]] = {
    "ABSTAIN.UNINTERPRETABLE": ("TPL_ABSTAIN_V1", ABSTAIN_TEXT),
    "CANINE.ALARM_INTRUDER": (
        "TPL_CANINE_ALARM_V1",
        "High-arousal bark sequence; correlates with external approach or territory alert. [Context unverified without visual input.]",
    ),
    "CANINE.PLAY_SOLICIT": (
        "TPL_CANINE_PLAY_V1",
        "Short, modulated bark/vocal cluster; correlates with conspecific or human play initiation. [Verify body posture.]",
    ),
    "CANINE.DISTRESS_ISOLATION": (
        "TPL_CANINE_DISTRESS_V1",
        "Whine/howl cluster; correlates with social separation or elevated stress arousal.",
    ),
    "CANINE.AGONISTIC_WARNING": (
        "TPL_CANINE_AGONISTIC_V1",
        "Low-frequency growl/snarl unit; correlates with defensive spacing or threat escalation. [Do not approach.]",
    ),
    "CANINE.CONTACT_GREETING": (
        "TPL_CANINE_CONTACT_V1",
        "Brief tonal greeting vocalization; correlates with reunion or affiliative approach.",
    ),
    "FELINE.AFFILIATIVE_SOLICIT": (
        "TPL_FELINE_AFFILIATIVE_V1",
        "Trill/chirp unit; correlates with friendly approach or social contact initiation.",
    ),
    "FELINE.DISTRESS_PAIN_CANDIDATE": (
        "TPL_FELINE_PAIN_V1",
        "Sustained yowl/low-pitched cry; correlates with high distress or possible physical discomfort. [Clinical check advised.]",
    ),
    "FELINE.AGONISTIC_DEFENSIVE": (
        "TPL_FELINE_AGONISTIC_V1",
        "Hiss/spit broadband burst; correlates with acute defensive threat or avoidance state. [Increase distance.]",
    ),
    "FELINE.DEMAND_RESOURCE_CANDIDATE": (
        "TPL_FELINE_DEMAND_V1",
        "Repetitive meow with rising/falling contour; correlates with human-directed attention or resource context. [Ambiguous without history.]",
    ),
    "FELINE.PREDATORY_FIXATION": (
        "TPL_FELINE_PREDATORY_V1",
        "Rapid chatter/staccato burst; correlates with visual fixation on unreachable prey stimulus.",
    ),
    "WILD.ALARM_AERIAL": (
        "TPL_WILD_ALARM_AERIAL_V1",
        "High-frequency alarm unit; correlates with overhead predator detection. [Directed referent inferred from field context.]",
    ),
    "WILD.ALARM_TERRESTRIAL": (
        "TPL_WILD_ALARM_TERRESTRIAL_V1",
        "Low/harsh alarm unit; correlates with ground-level predator detection. [Directed referent inferred from field context.]",
    ),
    "WILD.CONTACT_ADDRESSEE_CANDIDATE": (
        "TPL_WILD_CONTACT_V1",
        "Low-frequency rumble/whistle with individual-specific features; correlates with receiver-directed contact. [Cross-caller label unverified.]",
    ),
    "WILD.MOBBING_RECRUITMENT": (
        "TPL_WILD_MOBBING_V1",
        "Ordered alarm + recruitment sequence; correlates with group approach toward threat source. [Urgency ordering plausible.]",
    ),
    "WILD.GROUP_MOVEMENT_CUE": (
        "TPL_WILD_MOVEMENT_V1",
        "Repetitive contact/transition sequence; correlates with pending group travel initiation.",
    ),
}


def validate_gloss_payload(payload: dict[str, Any], ood_cutoff: float = 0.60) -> list[str]:
    """Return a list of schema/policy violations (empty list == PASS)."""
    errors: list[str] = []

    required_top = {
        "schema_version", "record_id", "generated_at_utc",
        "signal_layer", "epistemic_band", "analyst_gloss_layer",
        "pragmatic_context_layer", "rendered_template",
    }
    missing = required_top - set(payload.keys())
    if missing:
        return [f"missing required top-level fields: {sorted(missing)}"]

    if payload["schema_version"] != "anicorp_gloss_v1":
        errors.append("schema_version must equal 'anicorp_gloss_v1'")

    sig = payload["signal_layer"]
    eb = payload["epistemic_band"]
    ag = payload["analyst_gloss_layer"]
    tpl = payload["rendered_template"]

    if sig.get("end_ms", 0) <= sig.get("start_ms", 0):
        errors.append("signal_layer.end_ms must be > start_ms")

    band = eb.get("band")
    if band not in {"B0", "B1", "B2", "B3"}:
        errors.append(f"invalid epistemic_band.band: {band}")

    ood = float(sig.get("ood_score", 0.0))
    primary_tag = ag.get("primary_tag")
    text = tpl.get("text", "")

    # Hard B0 abstention gate
    if band == "B0" or ood >= ood_cutoff:
        if primary_tag != "ABSTAIN.UNINTERPRETABLE":
            errors.append(f"OOD ({ood:.2f}) or B0 band requires primary_tag == 'ABSTAIN.UNINTERPRETABLE'")
        if text != ABSTAIN_TEXT:
            errors.append("B0/OOD output must use exact locked ABSTAIN_TEXT")

    # Known tag & locked template check
    if primary_tag not in CANONICAL_TEMPLATES:
        errors.append(f"unknown primary_tag: {primary_tag}")
    else:
        exp_id, exp_text = CANONICAL_TEMPLATES[primary_tag]
        if tpl.get("template_id") != exp_id:
            errors.append(f"template_id mismatch: expected {exp_id}, got {tpl.get('template_id')}")
        if text != exp_text:
            errors.append(f"rendered text does not match locked template for {primary_tag}")

    # Anti-anthropomorphism regex gates
    if tpl.get("contains_first_person") is not False:
        errors.append("contains_first_person must be false")
    if tpl.get("contains_quotes") is not False:
        errors.append("contains_quotes must be false")
    if tpl.get("contains_tense_projection") is not False:
        errors.append("contains_tense_projection must be false")

    m = BANNED_TOKEN_RE.search(text)
    if m:
        errors.append(f"banned anthropomorphic token found: '{m.group(0)}'")
    if QUOTE_RE.search(text):
        errors.append("quotation marks are prohibited in rendered_template.text")
    if len(text) > 200:
        errors.append(f"rendered_template.text exceeds 200 chars ({len(text)})")

    return errors


def load_schema(schema_path: str | Path) -> dict[str, Any]:
    with open(schema_path, "r", encoding="utf-8") as f:
        return json.load(f)
