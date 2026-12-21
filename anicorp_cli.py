#!/usr/bin/env python3
"""
Project Echo v2.1 — Single-Command CLI Runner (Orcas + GitHub CLI + Gemini Helium).

Subcommands:
  orcas        List live zero-auth Orcasound S3 prefixes or sample remote WAV headers
               into JSONL manifest rows (no AWS credentials required).
  orca-detect  Classify a local mono WAV window into PULSED_CALL, WHISTLE,
               ECHOLOCATION_CLICK, VESSEL_MASKED, or AMBIENT using Echo DSP bands.
  sequence     Run information-theoretic analysis (H0/H1/H2 entropy, Markov permutation
               p-value, Zipf & Menzerath slopes) on a JSON list of discrete call tokens.
  datasets     List the verified open-source Orca dataset registry & SPDX license flags.
  ingest       Scan a directory of .wav files, extract acoustic features + SHA-256,
               parse CatMeows filenames when matched, and emit JSONL manifest rows.
  validate     Validate an anicorp_gloss_v1 JSON file against policy/schema gates.
  helium-audit Build a compliant gemini-helium request (--dry-run) or call the API
               and enforce gloss_validator policy gates on the returned JSON.
  cost         Compute AWS S3 Standard, Glacier Deep Archive, and egress costs.
  test         Run the full 14/14 automated verification suite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from catmeows_ingest import parse_catmeows_filename
from feature_extractor import extract_features, load_wav_mono
from gloss_validator import validate_gloss_payload
from helium_runner import (
    HELIUM_MODEL_ID,
    VALID_THINKING_LEVELS,
    build_helium_request,
    call_gemini_helium,
    load_event_json,
)
from manifest import classify_quarantine, estimate_storage_cost_usd
from orca_datasets import ORCA_OPEN_DATASETS
from orca_sequence_analyzer import analyze_call_sequence
from orca_unit_detector import analyze_orca_window
from orcasound_ingest import (
    fetch_wav_header_info,
    list_orcasound_prefix,
    write_jsonl,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_orcas(args: argparse.Namespace) -> int:
    if args.sample_wav:
        row = fetch_wav_header_info(
            key=args.sample_wav,
            bucket=args.bucket,
            header_bytes=args.header_bytes,
        )
        if args.output:
            write_jsonl([row], args.output)
            print(f"Sampled Orcasound WAV header -> {args.output}")
        else:
            print(json.dumps(row, indent=2))
        return 0

    items = list_orcasound_prefix(
        prefix=args.prefix,
        bucket=args.bucket,
        max_keys=args.limit,
    )
    rows = [it.to_dict() for it in items]
    if args.output:
        write_jsonl(rows, args.output)
        print(f"Listed {len(rows)} Orcasound object(s) -> {args.output}")
    else:
        print(json.dumps(rows, indent=2))
    return 0


def cmd_orca_detect(args: argparse.Namespace) -> int:
    wp = Path(args.wav_file)
    if not wp.is_file():
        print(f"ERROR: WAV file not found: {wp}", file=sys.stderr)
        return 2
    sig, sr = load_wav_mono(str(wp))
    res = analyze_orca_window(sig, sr)
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def cmd_sequence(args: argparse.Namespace) -> int:
    sp = Path(args.sequence_json)
    if not sp.is_file():
        print(f"ERROR: sequence JSON not found: {sp}", file=sys.stderr)
        return 2
    data = json.loads(sp.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        tokens = data.get("tokens", [])
        raw_bouts = data.get("bouts")
    elif isinstance(data, list):
        tokens = data
        raw_bouts = None
    else:
        print("ERROR: sequence JSON must be a list of tokens or {'tokens': [...]}", file=sys.stderr)
        return 2

    bouts = None
    if raw_bouts:
        bouts = [[(str(pair[0]), float(pair[1])) for pair in bout] for bout in raw_bouts]

    report = analyze_call_sequence(
        [str(t) for t in tokens],
        bouts=bouts,
        n_permutations=args.permutations,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def cmd_datasets(_args: argparse.Namespace) -> int:
    print(json.dumps([d.to_dict() for d in ORCA_OPEN_DATASETS], indent=2))
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        print(f"ERROR: input directory not found: {in_dir}", file=sys.stderr)
        return 2

    wav_files = sorted(p for p in in_dir.rglob("*.wav") if p.is_file())
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    skipped = 0
    for wp in wav_files:
        try:
            sig, sr = load_wav_mono(str(wp))
            feats = extract_features(sig, sr)
        except Exception as exc:
            print(f"[SKIP] {wp.name}: {exc}", file=sys.stderr)
            skipped += 1
            continue

        digest = sha256_file(wp)
        cm = parse_catmeows_filename(wp.name, sample_rate_hz=sr)
        if cm is not None:
            meta = cm.to_dict()
        else:
            com_ok, q_zone = classify_quarantine(args.corpus, args.license)
            meta = {
                "clip_id": f"ac_{digest[:16]}",
                "recording_id": wp.stem,
                "source_corpus": args.corpus,
                "source_record_id": wp.name,
                "scientific_name": args.taxon,
                "individual_id": None,
                "recordist_id": args.recordist,
                "sample_rate_hz": sr,
                "license_spdx": args.license,
                "commercial_ok": com_ok,
                "quarantine_zone": q_zone,
            }

        row = {
            **meta,
            "path": str(wp),
            "byte_length": wp.stat().st_size,
            "sha256_audio": digest,
            "features": feats.to_dict(),
        }
        rows.append(row)

    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"Ingested {len(rows)} WAV file(s) ({skipped} skipped) -> {out_path}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    jp = Path(args.json_file)
    if not jp.is_file():
        print(f"ERROR: file not found: {jp}", file=sys.stderr)
        return 2
    with open(jp, "r", encoding="utf-8") as f:
        payload = json.load(f)
    errs = validate_gloss_payload(payload, ood_cutoff=args.ood_cutoff)
    if errs:
        print(f"FAIL ({len(errs)} violation(s)):")
        for e in errs:
            print(f"  - {e}")
        return 1
    print(f"PASS: {jp.name} satisfies anicorp_gloss_v1 policy gates.")
    return 0


def cmd_helium_audit(args: argparse.Namespace) -> int:
    ep = Path(args.event_json)
    if not ep.is_file():
        print(f"ERROR: event JSON not found: {ep}", file=sys.stderr)
        return 2
    event_payload = load_event_json(ep)

    if args.dry_run:
        req = build_helium_request(
            event_payload,
            thinking_level=args.thinking_level,
            max_output_tokens=args.max_output_tokens,
        )
        out = {"model": HELIUM_MODEL_ID, "request": req}
        text = json.dumps(out, indent=2)
    else:
        record = call_gemini_helium(
            event_payload,
            thinking_level=args.thinking_level,
            max_output_tokens=args.max_output_tokens,
            ood_cutoff=args.ood_cutoff,
        )
        text = json.dumps(record, indent=2)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote Helium audit output -> {out_path}")
    else:
        print(text)
    return 0


def cmd_cost(args: argparse.Namespace) -> int:
    est = estimate_storage_cost_usd(
        raw_wav_tb=args.tb,
        flac_ratio=args.flac_ratio,
        months=args.months,
        internet_egress_runs=args.egress_runs,
    )
    print(json.dumps(est, indent=2))
    return 0


def cmd_test(_args: argparse.Namespace) -> int:
    return subprocess.call([sys.executable, str(HERE / "test_suite.py")])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="anicorp_cli",
        description="Project Echo v2.1 CLI (Orcas + GitHub CLI + Gemini Helium)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    po = sub.add_parser("orcas", help="Query live Orcasound zero-auth AWS Open Data S3")
    po.add_argument("--bucket", default="acoustic-sandbox", help="S3 bucket name")
    po.add_argument("--prefix", default="2020-06-26-SRKW-Lpod/", help="S3 prefix to list")
    po.add_argument("--limit", type=int, default=15, help="Max objects to list")
    po.add_argument("--sample-wav", default=None, help="Fetch header & RMS stats via byte-range for a WAV key")
    po.add_argument("--header-bytes", type=int, default=256_000, help="Leading bytes to fetch for --sample-wav")
    po.add_argument("-o", "--output", default=None, help="Optional JSONL output path")
    po.set_defaults(func=cmd_orcas)

    pd = sub.add_parser("orca-detect", help="Classify a local mono WAV window into an Orca acoustic unit")
    pd.add_argument("wav_file", help="Path to mono .wav file")
    pd.set_defaults(func=cmd_orca_detect)

    ps = sub.add_parser("sequence", help="Compute H0/H1/H2 entropy, permutation p-value, Zipf/Menzerath slopes")
    ps.add_argument("sequence_json", help="JSON file containing token list or {'tokens': [...], 'bouts': [...]}")
    ps.add_argument("--permutations", type=int, default=200, help="Shuffled-baseline permutations")
    ps.set_defaults(func=cmd_sequence)

    pds = sub.add_parser("datasets", help="Print verified open-source Orca dataset registry")
    pds.set_defaults(func=cmd_datasets)

    pi = sub.add_parser("ingest", help="Ingest a directory of .wav files into a JSONL manifest")
    pi.add_argument("input_dir", help="Directory containing .wav files")
    pi.add_argument("-o", "--output", default="manifest_out.jsonl", help="Output JSONL path")
    pi.add_argument("--corpus", default="anicorp_local", help="Fallback corpus name")
    pi.add_argument("--license", default="CC-BY-4.0", help="Fallback SPDX license")
    pi.add_argument("--taxon", default="orcinus_orca", help="Fallback scientific name")
    pi.add_argument("--recordist", default="local_operator", help="Fallback recordist ID")
    pi.set_defaults(func=cmd_ingest)

    pv = sub.add_parser("validate", help="Validate an anicorp_gloss_v1 JSON record")
    pv.add_argument("json_file", help="Path to JSON record")
    pv.add_argument("--ood-cutoff", type=float, default=0.60, help="OOD threshold forcing B0")
    pv.set_defaults(func=cmd_validate)

    ph = sub.add_parser(
        "helium-audit",
        help="Audit an event JSON using Gemini Helium (gemini-helium)",
    )
    ph.add_argument("event_json", help="Path to input event metadata JSON")
    ph.add_argument(
        "--thinking-level",
        choices=VALID_THINKING_LEVELS,
        default="high",
        help="Gemini Helium thinkingConfig.thinkingLevel",
    )
    ph.add_argument("--max-output-tokens", type=int, default=2048, help="Max output tokens")
    ph.add_argument("--ood-cutoff", type=float, default=0.60, help="OOD threshold forcing B0")
    ph.add_argument("--dry-run", action="store_true", help="Emit request JSON without calling API")
    ph.add_argument("-o", "--output", default=None, help="Optional output JSON path")
    ph.set_defaults(func=cmd_helium_audit)

    pc = sub.add_parser("cost", help="Estimate S3 storage and egress costs")
    pc.add_argument("--tb", type=float, default=1.0, help="Raw 96 kHz/16-bit mono WAV volume (TB)")
    pc.add_argument("--flac-ratio", type=float, default=0.65, help="FLAC ratio (1.0 = uncompressed WAV)")
    pc.add_argument("--months", type=int, default=1, help="Months stored")
    pc.add_argument("--egress-runs", type=int, default=1, help="Full internet egress downloads")
    pc.set_defaults(func=cmd_cost)

    pt = sub.add_parser("test", help="Run automated verification suite")
    pt.set_defaults(func=cmd_test)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
