# Project Echo (`v2.0`) — Open-Data Orca (*Orcinus orca*) Bioacoustics

Rebranded from AniCorp Phase 1 to **Echo**: a 100% **open-source-data-only** killer whale bioacoustics & sequence-analysis pipeline powered by zero-auth **Orcasound** AWS Open Data, **GitHub CLI (`gh`)** CI/CD, and **Gemini Helium (`gemini-helium`)** grounded gloss auditing (`anicorp_gloss_v1`).

See [`docs/echo_literature_review.md`](docs/echo_literature_review.md) for the full 10-agent peer-reviewed bibliography, dataset DOIs, and DSP specifications.

## Quickstart

```bash
pip install -r requirements.txt
python3 anicorp_cli.py test
```

### Query Live Zero-Auth Orcasound S3 Audio
```bash
python3 anicorp_cli.py orcas --prefix 2020-06-26-SRKW-Lpod/ --limit 10
python3 anicorp_cli.py orcas \
  --sample-wav 2020-06-26-SRKW-Lpod/20200626-1800-1900_local-smru-lime-kiln/LK_20200627_010059_960.wav
```

### Detect Orca Acoustic Units (Local WAV)
Separates **vessel noise (`20–800 Hz`)**, **pulsed calls (`800 Hz–10 kHz`)**, **whistles (`4–16 kHz`)**, and **echolocation clicks (`12–45 kHz`, `sr >= 96 kHz`)**:

```bash
python3 anicorp_cli.py orca-detect sample.wav
```

### Audit an Event with Gemini Helium (`gemini-helium`)
```bash
python3 anicorp_cli.py helium-audit event.json --dry-run --thinking-level high
```

## Module Map

| File | Purpose |
| :--- | :--- |
| `docs/echo_literature_review.md` | 10-agent verified bibliography, datasets (`Dalhousie`, `DCLDE 2027`, `DORI-SRKW`), and DSP thresholds. |
| `orca_unit_detector.py` | Pure-NumPy Orca unit segmenter & `<800 Hz` vessel-masking gate (`Veirs 2016`, `Bergler 2019`). |
| `orcasound_ingest.py` | Zero-auth HTTPS client for Orcasound AWS Open Data (`acoustic-sandbox`, `archive-orcasound-net`). |
| `anicorp_cli.py` | Single-command CLI (`orcas`, `orca-detect`, `ingest`, `validate`, `helium-audit`, `cost`, `test`). |
| `helium_runner.py` | `gemini-helium` REST client & contract enforcer (omits `temperature` / `thinking_budget`). |
| `.github/workflows/anicorp-ci.yml` | GitHub Actions CI running `python3 anicorp_cli.py test` (`12/12` checks). |
| `anicorp_gloss_v1.json` | JSON Schema (Draft 2020-12) for the `B0–B3` bounded glossing contract. |
| `gloss_validator.py` | Runtime anti-anthropomorphism & OOD abstention validator (`ood_score >= 0.60 -> B0`). |
| `calibration.py` | Temperature scaling, ECE/NLL/Brier, conformal prediction (`α = 0.10`), abstention gate. |
| `manifest.py` | DuckDB/Parquet DDL, SPDX quarantine allowlist, 4-axis Group-K-Fold splitter, S3 cost model. |
| `test_suite.py` | Automated `12/12` verification harness. |
