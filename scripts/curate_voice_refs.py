import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torchaudio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract clean reference voice clips from a longer recording.")
    parser.add_argument("--input", required=True, help="Input audio file (wav/mp3/flac).")
    parser.add_argument("--out_dir", default="outputs/curated_refs", help="Output folder for reference clips.")
    parser.add_argument("--sample_rate", type=int, default=24000, help="Output sample rate.")
    parser.add_argument("--target_secs", type=float, default=8.0, help="Target clip length in seconds.")
    parser.add_argument("--min_secs", type=float, default=4.0, help="Minimum kept clip length in seconds.")
    parser.add_argument("--max_secs", type=float, default=12.0, help="Maximum kept clip length in seconds.")
    parser.add_argument("--max_clips", type=int, default=8, help="Maximum number of clips to export.")
    parser.add_argument("--top_db", type=float, default=30.0, help="Silence threshold for segment detection.")
    return parser.parse_args()


def load_mono_resampled(path: Path, sr: int) -> torch.Tensor:
    wav, in_sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if in_sr != sr:
        wav = torchaudio.functional.resample(wav, in_sr, sr)
    wav = wav / max(wav.abs().max().item(), 1e-6)
    return wav.squeeze(0)


def detect_intervals(y: np.ndarray, top_db: float) -> List[Tuple[int, int]]:
    import librosa

    intervals = librosa.effects.split(y, top_db=top_db, frame_length=2048, hop_length=512)
    return [(int(s), int(e)) for s, e in intervals]


def merge_intervals(intervals: List[Tuple[int, int]], max_gap: int) -> List[Tuple[int, int]]:
    if not intervals:
        return []
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = merged[-1]
        if s - pe <= max_gap:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def slice_to_target_windows(start: int, end: int, target_len: int, min_len: int, max_len: int) -> List[Tuple[int, int]]:
    seg_len = end - start
    if seg_len < min_len:
        return []
    if seg_len <= max_len:
        return [(start, end)]
    windows: List[Tuple[int, int]] = []
    pos = start
    while pos < end:
        nxt = min(pos + target_len, end)
        if nxt - pos >= min_len:
            windows.append((pos, nxt))
        pos = nxt
    return windows


def score_segment(seg: torch.Tensor) -> float:
    rms = torch.sqrt(torch.mean(seg**2)).item()
    peak = seg.abs().max().item()
    dynamic = peak - rms
    return rms + 0.15 * dynamic


def main() -> None:
    args = parse_args()
    in_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sr = args.sample_rate
    wav = load_mono_resampled(in_path, sr)
    y = wav.numpy()

    intervals = detect_intervals(y, top_db=args.top_db)
    merged = merge_intervals(intervals, max_gap=int(0.25 * sr))

    target_len = int(args.target_secs * sr)
    min_len = int(args.min_secs * sr)
    max_len = int(args.max_secs * sr)

    candidates: List[Tuple[float, int, int]] = []
    for s, e in merged:
        for ws, we in slice_to_target_windows(s, e, target_len, min_len, max_len):
            seg = wav[ws:we]
            sc = score_segment(seg)
            candidates.append((sc, ws, we))

    if not candidates:
        raise RuntimeError("No valid speech segments found. Try lowering --top_db or --min_secs.")

    # Keep strongest clips, but keep temporal diversity by preferring non-overlapping segments.
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected: List[Tuple[float, int, int]] = []
    for item in candidates:
        _, s, e = item
        overlaps = any(not (e <= ss or s >= ee) for _, ss, ee in selected)
        if not overlaps:
            selected.append(item)
        if len(selected) >= args.max_clips:
            break

    selected.sort(key=lambda x: x[1])
    manifest = out_dir / "manifest.txt"
    with manifest.open("w", encoding="utf-8") as mf:
        mf.write(f"input={in_path}\n")
        mf.write(f"sample_rate={sr}\n")
        mf.write(f"selected_clips={len(selected)}\n\n")
        for i, (sc, s, e) in enumerate(selected, start=1):
            seg = wav[s:e].unsqueeze(0)
            out_path = out_dir / f"ref_{i:02d}.wav"
            torchaudio.save(str(out_path), seg, sr)
            mf.write(
                f"{out_path.name}: start={s/sr:.2f}s end={e/sr:.2f}s duration={(e-s)/sr:.2f}s score={sc:.5f}\n"
            )
            print(f"[curate_voice_refs] Wrote {out_path.name} ({(e-s)/sr:.2f}s)")

    print(f"[curate_voice_refs] Manifest: {manifest}")


if __name__ == "__main__":
    main()
