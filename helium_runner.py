"""
AniCorp Phase 1 v1.4 — Gemini Helium (`gemini-helium`) Grounded Gloss Auditor.

Enforces the official `gemini-helium` API contract:
  - Model ID: `gemini-helium` (replaces `gemini-4-hydrogen`)
  - Configures `thinkingConfig.thinkingLevel` in {"minimal", "low", "medium", "high", "xhigh"}
  - NEVER sends `temperature` (ignored) or `thinking_budget` (unsupported)
  - Requires strict JSON output validated through `gloss_validator.validate_gloss_payload`
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from gloss_validator import validate_gloss_payload

HELIUM_MODEL_ID = "gemini-helium"
VALID_THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")
DEFAULT_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

SYSTEM_INSTRUCTION = (
    "You are AniCorp's bounded functional bioacoustics auditor. "
    "Output ONLY a single JSON object conforming strictly to schema_version "
    "'anicorp_gloss_v1'. Never use first-person pronouns, quotation marks, "
    "mental-state verbs, or tense projections in rendered_template.text. "
    "If signal_layer.ood_score >= 0.60, force epistemic_band.band='B0', "
    "analyst_gloss_layer.primary_tag='ABSTAIN.UNINTERPRETABLE', and "
    "epistemic_band.abstention_reason='OOD_ACOUSTICS'."
)


def build_helium_request(
    event_payload: dict[str, Any],
    *,
    thinking_level: str = "high",
    max_output_tokens: int = 2048,
) -> dict[str, Any]:
    """Build a compliant `gemini-helium` generateContent request body."""
    if thinking_level not in VALID_THINKING_LEVELS:
        raise ValueError(
            f"Invalid thinking_level={thinking_level!r}; "
            f"must be one of {VALID_THINKING_LEVELS}"
        )

    prompt_text = (
        "Audit and emit a compliant anicorp_gloss_v1 JSON record for this "
        "bioacoustic event metadata:\n"
        + json.dumps(event_payload, indent=2, sort_keys=True)
    )

    body: dict[str, Any] = {
        "systemInstruction": {
            "parts": [{"text": SYSTEM_INSTRUCTION}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt_text}],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "maxOutputTokens": max_output_tokens,
            "thinkingConfig": {
                "thinkingLevel": thinking_level,
            },
        },
    }
    return body


def audit_helium_response(
    candidate_json: dict[str, Any],
    *,
    ood_cutoff: float = 0.60,
) -> tuple[bool, list[str]]:
    """Run hard anti-anthropomorphism and OOD abstention checks on model output."""
    errors = validate_gloss_payload(candidate_json, ood_cutoff=ood_cutoff)
    return (len(errors) == 0, errors)


def call_gemini_helium(
    event_payload: dict[str, Any],
    *,
    api_key: str | None = None,
    thinking_level: str = "high",
    max_output_tokens: int = 2048,
    timeout_sec: int = 60,
    ood_cutoff: float = 0.60,
) -> dict[str, Any]:
    """Invoke `gemini-helium` via REST and validate the returned JSON record."""
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Use --dry-run to inspect the request payload offline."
        )

    request_body = build_helium_request(
        event_payload,
        thinking_level=thinking_level,
        max_output_tokens=max_output_tokens,
    )
    url = f"{DEFAULT_API_BASE}/models/{HELIUM_MODEL_ID}:generateContent?key={key}"
    data = json.dumps(request_body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_resp = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini Helium HTTP {exc.code}: {detail}") from exc

    try:
        text = raw_resp["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected Gemini Helium response envelope: {raw_resp}") from exc

    parsed = json.loads(text)
    ok, errors = audit_helium_response(parsed, ood_cutoff=ood_cutoff)
    if not ok:
        raise ValueError(
            f"Gemini Helium output failed anicorp_gloss_v1 policy gates ({len(errors)}): "
            + "; ".join(errors)
        )
    return parsed


def load_event_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("Event JSON must be an object.")
    return obj
