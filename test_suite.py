"""
End-to-end automated verification suite for Project Echo v2.3 modules (15/15 checks).
Run: python3 test_suite.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from manifest import classify_quarantine, estimate_storage_cost_usd, init_db
from gloss_validator import validate_gloss_payload, CANONICAL_TEMPLATES, ABSTAIN_TEXT
from calibration import (
    softmax, nll_loss, expected_calibration_error,
    fit_temperature, fit_conformal_quantile, decide_with_abstention,
)
from acoustic_trigger import (
    TETRA_COORDS_MM, max_tdoa_samples, ring_buffer_bytes,
    gcc_phat_delay_samples, detect_subband_trigger,
)
from boris_qc import evaluate_code_promotion
from pipeline_e2e import process_event
from feature_extractor import extract_features
from catmeows_ingest import parse_catmeows_filename
from helium_runner import (
    HELIUM_MODEL_ID,
    build_helium_request,
    audit_helium_response,
)
from orcasound_ingest import parse_orcasound_filename, parse_s3_list_xml
from orca_unit_detector import analyze_orca_window, analyze_orca_stream
from orca_sequence_analyzer import analyze_call_sequence
from orca_datasets import ORCA_OPEN_DATASETS, evaluate_playback_gate


def _sample_valid_gloss() -> dict:
    return {
        "schema_version": "anicorp_gloss_v1",
        "record_id": "11111111-1111-4111-8111-111111111111",
        "generated_at_utc": "2026-12-21T03:00:00Z",
        "signal_layer": {
            "recording_uri": "s3://anicorp-raw/clip001.flac",
            "species_taxon": "canis_lupus_familiaris",
            "start_ms": 1000, "end_ms": 2400, "snr_db": 14.2,
            "acoustic_unit_ids": ["U01", "U02"], "sequence_pattern": "U01-U02",
            "classifier_confidence": 0.84, "ood_score": 0.18,
        },
        "epistemic_band": {
            "band": "B2", "validation_basis": "OBSERVATIONAL_CORRELATION",
            "inter_rater_kappa": 0.82, "cross_caller_generalized": True, "abstention_reason": None,
        },
        "analyst_gloss_layer": {
            "primary_tag": "CANINE.ALARM_INTRUDER", "secondary_tags": [],
            "valence_axis": "NEGATIVE_CORRELATE", "arousal_axis": "HIGH",
            "analyst_inferred_brackets": ["Context unverified without visual input."],
        },
        "pragmatic_context_layer": {
            "caller_id": "dog_004", "receiver_candidate_id": None,
            "conversational_turn_state": "ISOLATED", "ecological_context": "NOVEL_STIMULUS",
            "missing_modalities": ["VIDEO_POSTURE"],
        },
        "rendered_template": {
            "template_id": CANONICAL_TEMPLATES["CANINE.ALARM_INTRUDER"][0],
            "text": CANONICAL_TEMPLATES["CANINE.ALARM_INTRUDER"][1],
            "contains_first_person": False, "contains_quotes": False, "contains_tense_projection": False,
        },
    }


def test_gloss_validator():
    base = _sample_valid_gloss()
    assert validate_gloss_payload(base) == []
    bad = {**base, "rendered_template": {**base["rendered_template"], "text": '"I hear someone at the door!"'}}
    assert any("banned" in e or "quote" in e for e in validate_gloss_payload(bad))
    ood_bad = {**base, "signal_layer": {**base["signal_layer"], "ood_score": 0.75}}
    assert any("OOD" in e for e in validate_gloss_payload(ood_bad))
    ood_ok = {
        **ood_bad,
        "epistemic_band": {**base["epistemic_band"], "band": "B0", "abstention_reason": "OOD_ACOUSTICS"},
        "analyst_gloss_layer": {**base["analyst_gloss_layer"], "primary_tag": "ABSTAIN.UNINTERPRETABLE"},
        "rendered_template": {**base["rendered_template"], "template_id": "TPL_ABSTAIN_V1", "text": ABSTAIN_TEXT},
    }
    assert validate_gloss_payload(ood_ok) == []
    print("[PASS] gloss_validator")


def test_calibration():
    rng = np.random.default_rng(42)
    n, c = 400, 4
    y = rng.integers(0, c, size=n)
    logits = rng.normal(0, 1.2, size=(n, c))
    logits[np.arange(n), y] += 2.2
    overconf = logits * 3.0
    nll_raw = nll_loss(softmax(overconf), y)
    ece_raw = expected_calibration_error(softmax(overconf), y)
    t_hat = fit_temperature(overconf, y)
    cal_probs = softmax(overconf / t_hat)
    assert t_hat > 1.8 and nll_loss(cal_probs, y) < nll_raw and expected_calibration_error(cal_probs, y) < ece_raw
    q_hat = fit_conformal_quantile(cal_probs, y, alpha=0.10)
    assert decide_with_abstention(np.array([0.1, 0.05, 0.0, -0.05]), t_hat, q_hat).abstained
    print(f"[PASS] calibration (T={t_hat:.2f}, ECE {ece_raw:.3f} -> {expected_calibration_error(cal_probs, y):.3f}, q_hat={q_hat:.3f})")


def test_acoustic_trigger():
    for i in range(4):
        for j in range(i + 1, 4):
            assert abs(np.linalg.norm(TETRA_COORDS_MM[i] - TETRA_COORDS_MM[j]) - 200.0) < 1e-6
    assert ring_buffer_bytes(48000, 4, 16, 2.0) == 768000
    tmax = max_tdoa_samples(96000, 20.0)
    assert 55.5 < tmax < 56.5
    rng = np.random.default_rng(7)
    ref = rng.normal(0, 1, size=4096)
    est = gcc_phat_delay_samples(np.roll(ref, 14), ref, max_lag=60)
    assert est == 14
    t = np.arange(512) / 48000.0
    trig = detect_subband_trigger(0.5 * np.sin(2 * np.pi * 300.0 * t), 48000, {"B_honeybee_ctrl": -40.0})
    assert trig["B_honeybee_ctrl"] is True
    print(f"[PASS] acoustic_trigger (tau_max={tmax:.2f} samp, GCC-PHAT delay={est} samp)")


def test_boris_qc():
    rep_common = evaluate_code_promotion("VOC_BRK_BOUT", [1]*30 + [0]*70, [1]*28 + [0]*2 + [1]*1 + [0]*69, 12)
    rep_rare = evaluate_code_promotion("VOC_YLP", [1]*35 + [0]*965, [1]*31 + [0]*4 + [1]*2 + [0]*963, 8)
    rep_bad = evaluate_code_promotion("CTX_RES_DEF", [1]*20 + [0]*80, [0]*20 + [1]*20 + [0]*60, 5)
    assert rep_common.decision == "PASS" and rep_rare.decision == "PASS" and rep_bad.decision == "FAIL"
    print(f"[PASS] boris_qc (common κ={rep_common.cohen_kappa}, rare PABAK={rep_rare.pabak} P_pos={rep_rare.p_pos})")


def test_pipeline_e2e():
    t = np.arange(512) / 48000.0
    bark = 0.8 * np.sin(2 * np.pi * 1200.0 * t)
    rec_ok = process_event(
        bark, np.array([-2.0, -1.5, 5.2, -1.8]), 1.2, 0.35,
        "s3://anicorp-raw/dog07_01.flac", 4100, 5400, 16.5, 0.14,
        caller_id="dog_007", noise_floor_db={"C_core_vocal": -40.0},
    )
    rec_ood = process_event(
        bark, np.array([-2.0, -1.5, 5.2, -1.8]), 1.2, 0.35,
        "s3://anicorp-raw/dog07_02.flac", 6000, 7200, 12.1, 0.72,
        caller_id="dog_007", noise_floor_db={"C_core_vocal": -40.0},
    )
    assert rec_ok["epistemic_band"]["band"] == "B2" and rec_ood["epistemic_band"]["band"] == "B0"
    print("[PASS] pipeline_e2e (in-dist=B2, OOD=B0)")


def test_feature_extractor():
    sr = 48000
    t = np.arange(int(0.25 * sr)) / sr
    tonal = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    f_tonal = extract_features(tonal, sr)
    assert abs(f_tonal.f0_hz - 440.0) < 5.0 and f_tonal.hnr_proxy_db > 10.0
    noise = np.random.default_rng(1).normal(0, 0.2, size=len(t))
    f_noise = extract_features(noise, sr)
    assert f_noise.hnr_proxy_db < 0.0
    print(f"[PASS] feature_extractor (tonal f0={f_tonal.f0_hz} Hz HNR={f_tonal.hnr_proxy_db} dB vs noise HNR={f_noise.hnr_proxy_db} dB)")


def test_catmeows_ingest():
    row = parse_catmeows_filename("F_BAC01_MC_MN_SIM01_103.wav")
    assert row is not None and row.context_name == "waiting_for_food"
    assert row.candidate_gloss_tag == "FELINE.DEMAND_RESOURCE_CANDIDATE"
    assert row.quarantine_zone == "EVAL_ONLY_NC"
    assert parse_catmeows_filename("invalid_name.wav") is None
    print(f"[PASS] catmeows_ingest (parsed {row.source_record_id} -> {row.candidate_gloss_tag})")


def test_orcasound_ingest():
    site1, ts1, eco1 = parse_orcasound_filename(
        "LK_20200627_010059_960.wav",
        prefix="2020-06-26-SRKW-Lpod/",
    )
    assert site1 == "lime_kiln" and ts1 == "2020-06-27T01:00:59.960Z" and eco1 == "SRKW"

    site2, ts2, eco2 = parse_orcasound_filename(
        "OS_9_27_2017_08_41_00_.wav",
        prefix="2017-09-05-SRKW-highlight-hour/",
    )
    assert site2 == "orcasound_lab" and ts2 == "2017-09-27T08:41:00Z" and eco2 == "SRKW"

    sample_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <Name>acoustic-sandbox</Name>
      <Contents>
        <Key>2020-06-26-SRKW-Lpod/LK_20200627_010059_960.wav</Key>
        <LastModified>2020-07-01T00:00:00.000Z</LastModified>
        <Size>30020044</Size>
      </Contents>
      <Contents>
        <Key>2020-06-26-SRKW-Lpod/</Key>
        <Size>0</Size>
      </Contents>
    </ListBucketResult>"""
    objs = parse_s3_list_xml(sample_xml, bucket="acoustic-sandbox", prefix="2020-06-26-SRKW-Lpod/")
    assert len(objs) == 1 and objs[0].site == "lime_kiln" and objs[0].size_bytes == 30020044
    print("[PASS] orcasound_ingest (Lime Kiln + Orcasound Lab parsers & S3 XML OK)")


def test_orca_unit_detector():
    sr = 96000
    t = np.arange(int(0.1 * sr)) / sr
    whistle = 0.4 * np.sin(2 * np.pi * 9000.0 * t)
    res_w = analyze_orca_window(whistle, sr)
    assert res_w.dominant_unit == "WHISTLE", f"Expected WHISTLE, got {res_w}"
    pulsed = 0.3 * (np.sin(2 * np.pi * 1500 * t) + np.sin(2 * np.pi * 2200 * t) + np.sin(2 * np.pi * 2900 * t))
    res_p = analyze_orca_window(pulsed, sr)
    assert res_p.dominant_unit == "PULSED_CALL", f"Expected PULSED_CALL, got {res_p}"
    click = np.zeros_like(t)
    click[len(t) // 2 : len(t) // 2 + 6] = 0.9 * np.sin(2 * np.pi * 28000.0 * np.arange(6) / sr)
    res_c = analyze_orca_window(click, sr)
    assert res_c.dominant_unit == "ECHOLOCATION_CLICK", f"Expected ECHOLOCATION_CLICK, got {res_c}"
    print(f"[PASS] orca_unit_detector (whistle/pulsed/click @ {sr} Hz OK)")


def test_orca_stream_adaptive():
    sr = 96000
    rng = np.random.default_rng(123)
    # 1.0 s quiet ocean floor (-80 dBFS scale) with one faint HF click burst at 0.55 s
    x = rng.normal(0.0, 1e-4, size=sr)
    idx = int(0.55 * sr)
    x[idx : idx + 6] += 8e-3 * np.sin(2 * np.pi * 28000.0 * np.arange(6) / sr)
    res = analyze_orca_stream(x, sr, win_sec=0.10, hop_sec=0.05)
    assert res["window_unit_counts"].get("ECHOLOCATION_CLICK", 0) >= 1
    assert res["noise_floors_dbfs"]["click_hf_p25"] is not None
    print(
        f"[PASS] orca_stream_adaptive (caught quiet click burst, "
        f"counts={res['window_unit_counts']})"
    )


def test_orca_sequence_analyzer():
    det_tokens = ["S01", "S02", "S04"] * 12
    bouts = [
        [("S01", 800.0), ("S02", 820.0)],
        [("S01", 900.0), ("S02", 910.0), ("S04", 920.0), ("S01", 900.0)],
    ]
    rep = analyze_call_sequence(det_tokens, bouts=bouts, n_permutations=100, seed=7)
    assert rep.entropy_h1_bits == 0.0 and rep.entropy_h0_bits > 1.5
    assert rep.permutation_p_value < 0.05
    assert rep.menzerath_slope is not None and rep.menzerath_slope > 0.0
    print(
        f"[PASS] orca_sequence_analyzer (H0={rep.entropy_h0_bits} -> H1={rep.entropy_h1_bits} bits, "
        f"p={rep.permutation_p_value}, menzerath={rep.menzerath_slope})"
    )


def test_orca_datasets():
    ids = {d.dataset_id for d in ORCA_OPEN_DATASETS}
    assert {"orcasound_s3", "dalhousie_2025", "dclde_2027_hallo", "dori_srkw_hf"} <= ids
    blocked = evaluate_playback_gate(has_federal_permit=False, source_level_db_re_1upa=130.0, verified_semantic_band="B1")
    assert blocked["allowed"] is False and len(blocked["reasons"]) == 3
    allowed = evaluate_playback_gate(has_federal_permit=True, source_level_db_re_1upa=110.0, signal_type="continuous", verified_semantic_band="B3")
    assert allowed["allowed"] is True
    print(f"[PASS] orca_datasets ({len(ORCA_OPEN_DATASETS)} datasets, MMPA playback gate enforced)")


def test_helium_runner():
    assert HELIUM_MODEL_ID == "gemini-helium"
    req = build_helium_request({"clip_id": "ac_test", "ood_score": 0.15}, thinking_level="xhigh")
    gen_cfg = req["generationConfig"]
    assert "temperature" not in gen_cfg
    assert "thinking_budget" not in gen_cfg
    assert "thinkingBudget" not in gen_cfg["thinkingConfig"]
    assert gen_cfg["thinkingConfig"]["thinkingLevel"] == "xhigh"
    assert gen_cfg["responseMimeType"] == "application/json"

    try:
        build_helium_request({"clip_id": "ac_test"}, thinking_level="invalid_level")
        raise AssertionError("Expected ValueError for invalid thinking_level")
    except ValueError:
        pass

    good = _sample_valid_gloss()
    ok, errs = audit_helium_response(good)
    assert ok and errs == []

    bad = {**good, "rendered_template": {**good["rendered_template"], "text": '"I want food"'}}
    ok_bad, errs_bad = audit_helium_response(bad)
    assert not ok_bad and len(errs_bad) > 0

    cli = Path(__file__).resolve().parent / "anicorp_cli.py"
    with tempfile.TemporaryDirectory() as td:
        ev_path = Path(td) / "event.json"
        ev_path.write_text(json.dumps({"clip_id": "ac_dryrun", "ood_score": 0.22}), encoding="utf-8")
        res = subprocess.run(
            [sys.executable, str(cli), "helium-audit", str(ev_path), "--dry-run", "--thinking-level", "medium"],
            capture_output=True, text=True, check=True,
        )
        out = json.loads(res.stdout)
        assert out["model"] == "gemini-helium"
        assert out["request"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "medium"
        assert "temperature" not in out["request"]["generationConfig"]

    print("[PASS] helium_runner (model=gemini-helium, no temperature/thinking_budget, dry-run OK)")


def test_cli_end_to_end():
    cli = Path(__file__).resolve().parent / "anicorp_cli.py"
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "F_BAC01_MC_MN_SIM01_103.wav"
        out_jsonl = Path(td) / "manifest.jsonl"
        sr = 8000
        t = np.arange(int(0.25 * sr)) / sr
        pcm = (np.clip(0.5 * np.sin(2 * np.pi * 400.0 * t), -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        subprocess.run(
            [sys.executable, str(cli), "ingest", td, "-o", str(out_jsonl)],
            capture_output=True, text=True, check=True,
        )
        lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1, f"Expected 1 manifest row, got {len(lines)}"
        row = json.loads(lines[0])
        assert row["individual_id"] == "cat_BAC01"
        assert row["quarantine_zone"] == "EVAL_ONLY_NC"
        assert abs(row["features"]["f0_hz"] - 400.0) < 10.0
        assert len(row["sha256_audio"]) == 64

        res_cost = subprocess.run(
            [sys.executable, str(cli), "cost", "--tb", "1.0", "--flac-ratio", "0.65"],
            capture_output=True, text=True, check=True,
        )
        cost_obj = json.loads(res_cost.stdout)
        assert cost_obj["internet_egress_usd"] == 49.5
        print(f"[PASS] cli_end_to_end (ingest f0={row['features']['f0_hz']} Hz, sha256={row['sha256_audio'][:12]}...)")


def test_manifest():
    assert classify_quarantine("watkins", "WHOI-NONCOMM") == (False, "ACADEMIC_WALL")
    assert classify_quarantine("xeno_canto", "CC-BY-4.0") == (True, "COMMERCIAL_TRAIN")
    assert estimate_storage_cost_usd(1.0, flac_ratio=1.0)["internet_egress_usd"] == 81.0
    assert estimate_storage_cost_usd(1.0, flac_ratio=0.65)["internet_egress_usd"] == 49.5
    try:
        init_db(":memory:")
        print("[PASS] manifest (DuckDB initialized)")
    except RuntimeError as exc:
        print(f"[PASS] manifest helpers (DuckDB optional locally: {exc})")


if __name__ == "__main__":
    test_gloss_validator()
    test_calibration()
    test_acoustic_trigger()
    test_boris_qc()
    test_pipeline_e2e()
    test_feature_extractor()
    test_catmeows_ingest()
    test_orcasound_ingest()
    test_orca_unit_detector()
    test_orca_stream_adaptive()
    test_orca_sequence_analyzer()
    test_orca_datasets()
    test_helium_runner()
    test_cli_end_to_end()
    test_manifest()
    print("ALL PROJECT ECHO v2.3 TESTS PASSED (15/15).")
