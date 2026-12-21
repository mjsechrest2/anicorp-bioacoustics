# AniCorp Phase 1 — Bounded Functional Glossing (`v1.4`)

Scientific bioacoustics pipeline built for **GitHub CLI (`gh`)** CI/CD and **Gemini Helium (`gemini-helium`)** grounded gloss auditing, replacing ungrounded "first-person animal translation" with **calibrated, non-propositional functional glossing** (`anicorp_gloss_v1`).

## Quickstart

```bash
pip install -r requirements.txt
python3 anicorp_cli.py test
```

### Audit an event with Gemini Helium (`gemini-helium`)
Builds a compliant `gemini-helium` request (uses `thinkingConfig.thinkingLevel`, omits `temperature` and `thinking_budget`) and validates any model output against `anicorp_gloss_v1` policy gates:

```bash
# Offline payload inspection (no API key required)
python3 anicorp_cli.py helium-audit event.json --dry-run --thinking-level high

# Live audit (requires GEMINI_API_KEY in environment)
export GEMINI_API_KEY="your-key"
python3 anicorp_cli.py helium-audit event.json --thinking-level high -o gloss_out.json
```

### Ingest a local folder of `.wav` files
```bash
python3 anicorp_cli.py ingest ./wav_samples -o manifest_out.jsonl
```

### Validate a gloss record & estimate S3 costs
```bash
python3 anicorp_cli.py validate sample_record.json
python3 anicorp_cli.py cost --tb 1.0 --flac-ratio 0.65 --months 3 --egress-runs 1
```

## GitHub CLI (`gh`) Workflow

```bash
# Create repository and push (choose --private or --public)
gh repo create mjsechrest2/anicorp-bioacoustics --private --source=. --remote=origin --push

# Trigger remote verification workflow on GitHub Actions
gh workflow run anicorp-ci.yml
gh run list --workflow=anicorp-ci.yml
```

## Module Map

| File | Purpose |
| :--- | :--- |
| `anicorp_cli.py` | Single-command CLI (`ingest`, `validate`, `helium-audit`, `cost`, `test`). |
| `helium_runner.py` | `gemini-helium` REST client & contract enforcer (no `temperature`/`thinking_budget`, strict JSON validation). |
| `.github/workflows/anicorp-ci.yml` | GitHub Actions CI running `python3 anicorp_cli.py test` on push, PR, and `workflow_dispatch`. |
| `anicorp_gloss_v1.json` | JSON Schema (Draft 2020-12) for the `B0–B3` semantic output contract. |
| `gloss_validator.py` | Runtime validator banning first-person pronouns, quotes, mental-state verbs, and enforcing `ood_score >= 0.60 -> B0`. |
| `calibration.py` | Temperature scaling, 15-bin ECE, NLL, Brier score, split conformal prediction (`α = 0.10`), and Stage-3 abstention gate. |
| `acoustic_trigger.py` | 200 mm 4-mic tetrahedral TDoA geometry, 48 kHz / 16-bit ring-buffer sizing (`750 KiB` 2 s pre-roll), 4-band STFT trigger, GCC-PHAT. |
| `feature_extractor.py` | Pure-NumPy WAV loader and Affective Marker Matrix feature extraction. |
| `catmeows_ingest.py` | Official `CatMeows` filename parser (`C_NNNNN_BB_SS_OOOOO_RXX.wav`) tagged `EVAL_ONLY_NC`. |
| `boris_qc.py` | Rarity-stratified inter-rater reliability gate (`κ`, `α`, `PABAK`, `P_pos`). |
| `manifest.py` | DuckDB/Parquet DDL, SPDX quarantine allowlist, deterministic SHA-256 4-axis Group-K-Fold splitter, S3 cost model. |
| `pipeline_e2e.py` | End-to-end trigger → calibration → abstention → validated `anicorp_gloss_v1` JSON builder. |
| `test_suite.py` | Automated `10/10` verification harness. |

## Core Guardrails
- **Zero fake quotes:** First-person pronouns, mental-state verbs, tense projections, and quotation marks fail CI/runtime validation.
- **Helium API contract:** `helium_runner.py` targets `gemini-helium`, configures `thinkingConfig.thinkingLevel`, and omits ignored/unsupported `temperature` and `thinking_budget` fields.
- **License quarantine:** Non-commercial corpora (`Watkins`, `BEANS-Next`, raw `BirdSet` train wrapper, `ROOTS`) stay isolated in `ACADEMIC_WALL` / `EVAL_ONLY_NC`.
- **Anti-leakage splits:** Partition strictly at `recording_id` level across individual, site/recordist, time, and taxon *before* windowing or augmentation.
