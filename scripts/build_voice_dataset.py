import argparse
import csv
import json
import math
import random
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import torchaudio

from TTS.demos.xtts_ft_demo.utils.formatter import format_audio_list

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


@dataclass
class ClipMetrics:
    audio_file: str
    text: str
    speaker_name: str
    duration_sec: float
    rms_db: float
    silence_ratio: float
    text_len: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and curate a voice dataset from raw recordings for XTTS fine-tuning."
    )
    parser.add_argument(
        "--audio",
        nargs="+",
        required=True,
        help="Input audio files and/or directories.",
    )
    parser.add_argument("--language", default="en", help="ASR language passed to Whisper.")
    parser.add_argument("--speaker_name", default="coqui", help="Speaker label in metadata.")
    parser.add_argument(
        "--out_dir",
        default="output_timestamp",
        help="Dataset output directory. Use 'output_timestamp' for auto folder in outputs/.",
    )
    parser.add_argument("--eval_ratio", type=float, default=0.15, help="Eval split ratio after curation.")

    parser.add_argument("--min_sec", type=float, default=2.5, help="Minimum clip duration seconds.")
    parser.add_argument("--max_sec", type=float, default=6.0, help="Maximum clip duration seconds.")
    parser.add_argument("--min_rms_db", type=float, default=-40.0, help="Minimum RMS loudness in dBFS.")
    parser.add_argument(
        "--max_silence_ratio",
        type=float,
        default=0.45,
        help="Maximum ratio of low-energy samples in a clip.",
    )
    parser.add_argument(
        "--silence_db",
        type=float,
        default=-45.0,
        help="Amplitude threshold (dBFS) used to compute silence ratio.",
    )
    parser.add_argument("--min_text_chars", type=int, default=8, help="Minimum transcript length.")
    parser.add_argument("--max_text_chars", type=int, default=220, help="Maximum transcript length.")
    parser.add_argument(
        "--dedupe_text",
        action="store_true",
        help="Drop duplicate normalized transcript lines.",
    )
    parser.add_argument(
        "--prune_unused_wavs",
        action="store_true",
        help="Delete wav chunks not selected by QC filters.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed for deterministic split.")
    return parser.parse_args()


def resolve_inputs(items: List[str]) -> List[str]:
    files: List[Path] = []
    for item in items:
        p = Path(item).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input not found: {p}")
        if p.is_file():
            if p.suffix.lower() in AUDIO_EXTS:
                files.append(p)
            continue
        for child in p.rglob("*"):
            if child.is_file() and child.suffix.lower() in AUDIO_EXTS:
                files.append(child)
    unique = sorted({f.resolve() for f in files})
    if not unique:
        raise RuntimeError("No audio files found in --audio inputs.")
    return [str(p) for p in unique]


def _read_metadata(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="|")
        for row in reader:
            rows.append(row)
    return rows


def _write_metadata(path: Path, rows: List[Dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_file", "text", "speaker_name"], delimiter="|")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _normalize_text(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def clip_metrics(dataset_dir: Path, row: Dict[str, str], silence_threshold_amp: float) -> ClipMetrics:
    wav_path = dataset_dir / row["audio_file"]
    wav, sr = torchaudio.load(str(wav_path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    mono = wav.squeeze()
    duration = float(mono.shape[-1]) / float(sr)
    rms = float(mono.pow(2).mean().sqrt().item())
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    silence_ratio = float((mono.abs() < silence_threshold_amp).float().mean().item())
    text = (row.get("text") or "").strip()
    return ClipMetrics(
        audio_file=row["audio_file"],
        text=text,
        speaker_name=row.get("speaker_name") or "coqui",
        duration_sec=duration,
        rms_db=rms_db,
        silence_ratio=silence_ratio,
        text_len=len(text),
    )


def filter_rows(
    rows: List[Dict[str, str]],
    dataset_dir: Path,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], Dict[str, int], List[Dict[str, object]]]:
    silence_threshold_amp = 10.0 ** (args.silence_db / 20.0)
    kept: List[Dict[str, str]] = []
    rejected: List[Dict[str, str]] = []
    reasons_count: Dict[str, int] = {}
    qc_rows: List[Dict[str, object]] = []
    seen_text = set()

    for row in rows:
        m = clip_metrics(dataset_dir, row, silence_threshold_amp)
        reasons: List[str] = []
        if m.duration_sec < args.min_sec:
            reasons.append("too_short")
        if m.duration_sec > args.max_sec:
            reasons.append("too_long")
        if m.rms_db < args.min_rms_db:
            reasons.append("too_quiet")
        if m.silence_ratio > args.max_silence_ratio:
            reasons.append("too_silent")
        if m.text_len < args.min_text_chars:
            reasons.append("text_too_short")
        if m.text_len > args.max_text_chars:
            reasons.append("text_too_long")

        norm = _normalize_text(m.text)
        if args.dedupe_text and norm:
            if norm in seen_text:
                reasons.append("duplicate_text")
            else:
                seen_text.add(norm)

        qc_entry = asdict(m)
        qc_entry["status"] = "kept" if not reasons else "rejected"
        qc_entry["reasons"] = ",".join(reasons)
        qc_rows.append(qc_entry)

        if reasons:
            rejected.append(row)
            for reason in reasons:
                reasons_count[reason] = reasons_count.get(reason, 0) + 1
        else:
            kept.append(row)

    return kept, rejected, reasons_count, qc_rows


def write_qc_report(out_dir: Path, qc_rows: List[Dict[str, object]]) -> Path:
    path = out_dir / "qc_report.csv"
    fieldnames = [
        "audio_file",
        "status",
        "reasons",
        "duration_sec",
        "rms_db",
        "silence_ratio",
        "text_len",
        "speaker_name",
        "text",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in qc_rows:
            writer.writerow(row)
    return path


def prune_unused_wavs(dataset_dir: Path, keep_audio_files: List[str]) -> int:
    keep = {str((dataset_dir / rel).resolve()) for rel in keep_audio_files}
    removed = 0
    wav_dir = dataset_dir / "wavs"
    if not wav_dir.exists():
        return 0
    for wav in wav_dir.rglob("*.wav"):
        if str(wav.resolve()) not in keep:
            wav.unlink(missing_ok=True)
            removed += 1
    return removed


def main() -> None:
    args = parse_args()
    inputs = resolve_inputs(args.audio)
    if args.out_dir == "output_timestamp":
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(f"outputs/voice_dataset_{stamp}").resolve()
    else:
        out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[build_voice_dataset] Inputs: {len(inputs)} files")
    print("[build_voice_dataset] Step 1/3: Segment + transcribe with Whisper...")
    train_csv, eval_csv, total_seconds = format_audio_list(
        inputs,
        target_language=args.language,
        out_path=str(out_dir),
        eval_percentage=max(0.01, min(args.eval_ratio, 0.5)),
        speaker_name=args.speaker_name,
    )

    print(f"[build_voice_dataset] Raw dataset audio seconds: {total_seconds:.2f}")
    all_rows = _read_metadata(Path(train_csv)) + _read_metadata(Path(eval_csv))

    print("[build_voice_dataset] Step 2/3: Apply QC filters...")
    kept, rejected, reason_counts, qc_rows = filter_rows(all_rows, out_dir, args)
    if len(kept) < 10:
        raise RuntimeError(
            f"QC kept only {len(kept)} clips out of {len(all_rows)}. Relax thresholds or add more source audio."
        )

    rng = random.Random(args.seed)
    rng.shuffle(kept)
    n_eval = max(1, int(len(kept) * args.eval_ratio))
    eval_rows = kept[:n_eval]
    train_rows = kept[n_eval:]
    _write_metadata(Path(train_csv), train_rows)
    _write_metadata(Path(eval_csv), eval_rows)

    qc_report = write_qc_report(out_dir, qc_rows)

    removed = 0
    if args.prune_unused_wavs:
        removed = prune_unused_wavs(out_dir, [r["audio_file"] for r in kept])

    print("[build_voice_dataset] Step 3/3: Write manifest...")
    manifest = out_dir / "dataset_manifest.json"
    manifest_obj = {
        "inputs": inputs,
        "language": args.language,
        "speaker_name": args.speaker_name,
        "out_dir": str(out_dir),
        "total_seconds_raw": total_seconds,
        "clips_total_raw": len(all_rows),
        "clips_kept": len(kept),
        "clips_rejected": len(rejected),
        "train_clips": len(train_rows),
        "eval_clips": len(eval_rows),
        "filters": {
            "min_sec": args.min_sec,
            "max_sec": args.max_sec,
            "min_rms_db": args.min_rms_db,
            "max_silence_ratio": args.max_silence_ratio,
            "silence_db": args.silence_db,
            "min_text_chars": args.min_text_chars,
            "max_text_chars": args.max_text_chars,
            "dedupe_text": args.dedupe_text,
        },
        "reason_counts": reason_counts,
        "metadata_train_csv": str(Path(train_csv)),
        "metadata_eval_csv": str(Path(eval_csv)),
        "qc_report_csv": str(qc_report),
        "prune_unused_wavs": args.prune_unused_wavs,
        "pruned_wav_count": removed,
    }
    with manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest_obj, f, indent=2)

    print(
        f"[build_voice_dataset] Done: raw={len(all_rows)} kept={len(kept)} "
        f"train={len(train_rows)} eval={len(eval_rows)} rejected={len(rejected)}"
    )
    print(f"[build_voice_dataset] Train CSV: {train_csv}")
    print(f"[build_voice_dataset] Eval  CSV: {eval_csv}")
    print(f"[build_voice_dataset] QC report: {qc_report}")
    print(f"[build_voice_dataset] Manifest: {manifest}")


if __name__ == "__main__":
    main()

