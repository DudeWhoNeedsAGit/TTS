import argparse
import csv
import gc
import os
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import List

# Work around duplicate OpenMP runtime initialization on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torchaudio

from TTS.demos.xtts_ft_demo.utils.formatter import format_audio_list
from TTS.demos.xtts_ft_demo.utils.gpt_train import train_gpt
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts


def _is_valid_torch_checkpoint(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        torch.load(str(path), map_location="cpu")
        return True
    except Exception:
        return False


def _invalidate_corrupt_base_checkpoint(run_out_dir: Path) -> Path:
    """
    train_gpt() only downloads XTTS base files when they are missing.
    If model.pth exists but is corrupted, remove it so train_gpt() redownloads.
    """
    run_local_ckpt = run_out_dir / "run" / "training" / "XTTS_v2.0_original_model_files" / "model.pth"
    cache_ckpt = None
    cache_dir = os.environ.get("XTTS_BASE_CACHE_DIR")
    if cache_dir:
        cache_ckpt = Path(cache_dir).expanduser().resolve() / "model.pth"

    for model_pth in [p for p in [run_local_ckpt, cache_ckpt] if p is not None]:
        if model_pth.exists() and not _is_valid_torch_checkpoint(model_pth):
            print(f"[xtts_finetune] Removing corrupt base checkpoint: {model_pth}")
            try:
                model_pth.unlink(missing_ok=True)
            except PermissionError:
                # Windows can keep the file locked; switch to a fresh output folder.
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                new_out = Path(f"{run_out_dir}_{stamp}").resolve()
                print(
                    "[xtts_finetune] model.pth is locked. "
                    f"Switching run output to a fresh directory: {new_out}"
                )
                new_out.mkdir(parents=True, exist_ok=True)
                return new_out
    return run_out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune XTTS on custom voice data and run inference samples.")
    parser.add_argument("--audio", nargs="+", default=None, help="Input source audio files (wav/mp3/flac).")
    parser.add_argument("--train_csv", default=None, help="Optional prebuilt metadata_train.csv path.")
    parser.add_argument("--eval_csv", default=None, help="Optional prebuilt metadata_eval.csv path.")
    parser.add_argument("--language", default="en", help="Dataset and inference language.")
    parser.add_argument(
        "--out_dir",
        default="output_timestamp",
        help="Run output directory. Use 'output_timestamp' for an auto timestamped folder.",
    )
    parser.add_argument("--epochs", type=int, default=4, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=1, help="Training batch size.")
    parser.add_argument("--grad_accum", type=int, default=12, help="Gradient accumulation steps.")
    parser.add_argument(
        "--num_loader_workers",
        type=int,
        default=None,
        help="Train dataloader workers. Default auto: 0 on Windows, 4 on non-Windows.",
    )
    parser.add_argument(
        "--num_eval_loader_workers",
        type=int,
        default=None,
        help="Eval dataloader workers. Default: same as num_loader_workers.",
    )
    parser.add_argument("--lr", type=float, default=1e-05, help="Initial learning rate.")
    parser.add_argument(
        "--lr_end",
        type=float,
        default=5e-06,
        help="Target end learning rate. If lower than --lr, cosine decay is enabled.",
    )
    parser.add_argument("--max_audio_len_sec", type=int, default=4, help="Max sample length in seconds.")
    parser.add_argument(
        "--chunk_profile",
        choices=["none", "short", "balanced"],
        default="short",
        help="Optional post-processing profile to filter dataset chunk durations.",
    )
    parser.add_argument(
        "--min_chunk_sec",
        type=float,
        default=None,
        help="Optional min chunk duration override in seconds.",
    )
    parser.add_argument(
        "--max_chunk_sec",
        type=float,
        default=None,
        help="Optional max chunk duration override in seconds.",
    )
    parser.add_argument(
        "--precision",
        choices=["bf16", "fp16", "fp32"],
        default="bf16",
        help="Training precision mode. bf16 is generally the most stable on RTX 40xx.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run training without saving model checkpoints.",
    )
    parser.add_argument(
        "--eval_text",
        nargs="*",
        default=[
            "Good morning. I am ready to help.",
            "Current status: all systems are online.",
            "Reminder set for seven PM. I will notify you on time.",
        ],
        help="One or more phrases for post-training sample generation.",
    )
    return parser.parse_args()


def resolve_paths(paths: List[str]) -> List[str]:
    out = []
    for p in paths:
        rp = Path(p).expanduser().resolve()
        if not rp.exists():
            raise FileNotFoundError(f"Audio not found: {rp}")
        out.append(str(rp))
    return out


def find_best_model(run_path: Path) -> Path:
    candidate = run_path / "best_model.pth"
    if candidate.exists():
        return candidate
    found = sorted(run_path.rglob("best_model.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not found:
        raise FileNotFoundError(f"Could not find best_model.pth under {run_path}")
    return found[0]


def _resolve_chunk_limits(profile: str, min_override: float, max_override: float, max_audio_len_sec: float):
    defaults = {
        "none": (None, None),
        "short": (2.5, 6.0),
        "balanced": (2.0, 7.0),
    }
    min_sec, max_sec = defaults[profile]
    if min_override is not None:
        min_sec = min_override
    if max_override is not None:
        max_sec = max_override

    # Keep filtering limits aligned with training max audio length so eval
    # samples are not dropped later by dataset max_wav_length checks.
    if max_sec is not None:
        max_sec = min(max_sec, float(max_audio_len_sec))

    if min_sec is not None and max_sec is not None and min_sec >= max_sec:
        # Auto-relax lower bound to keep a valid range on very small caps.
        min_sec = max(0.5, max_sec - 1.0)

    if min_sec is not None and max_sec is not None and min_sec >= max_sec:
        raise ValueError("--min_chunk_sec must be lower than --max_chunk_sec")
    return min_sec, max_sec


def _read_metadata(path: Path):
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="|")
        for row in reader:
            rows.append(row)
    return rows


def _write_metadata(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_file", "text", "speaker_name"], delimiter="|")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _chunk_duration_seconds(dataset_dir: Path, rel_audio_path: str) -> float:
    info = torchaudio.info(str(dataset_dir / rel_audio_path))
    return float(info.num_frames) / float(info.sample_rate)


def _metadata_total_seconds(csv_path: str) -> float:
    csv_p = Path(csv_path).resolve()
    dataset_dir = csv_p.parent
    total = 0.0
    for row in _read_metadata(csv_p):
        total += _chunk_duration_seconds(dataset_dir, row["audio_file"])
    return total


def apply_chunk_filtering(train_csv: str, eval_csv: str, min_sec: float, max_sec: float, eval_ratio: float = 0.15):
    dataset_dir = Path(train_csv).resolve().parent
    train_rows = _read_metadata(Path(train_csv))
    eval_rows = _read_metadata(Path(eval_csv))
    all_rows = train_rows + eval_rows
    before = len(all_rows)

    kept = []
    for row in all_rows:
        dur = _chunk_duration_seconds(dataset_dir, row["audio_file"])
        if min_sec is not None and dur < min_sec:
            continue
        if max_sec is not None and dur > max_sec:
            continue
        kept.append(row)

    if len(kept) < 10:
        raise RuntimeError(
            f"Chunk filtering is too strict: only {len(kept)} clips left from {before}. "
            "Relax limits or use a different chunk profile."
        )

    random.Random(42).shuffle(kept)
    n_eval = max(1, int(len(kept) * eval_ratio))
    eval_new = kept[:n_eval]
    train_new = kept[n_eval:]

    _write_metadata(Path(train_csv), train_new)
    _write_metadata(Path(eval_csv), eval_new)
    print(
        f"[xtts_finetune] Chunk filter applied: {before} -> {len(kept)} clips "
        f"(train={len(train_new)}, eval={len(eval_new)}), limits=({min_sec}, {max_sec})s"
    )


def save_inference_samples(
    model: Xtts,
    language: str,
    speaker_ref: str,
    eval_texts: List[str],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
        audio_path=speaker_ref,
        gpt_cond_len=model.config.gpt_cond_len,
        max_ref_length=model.config.max_ref_len,
        sound_norm_refs=model.config.sound_norm_refs,
    )
    for idx, text in enumerate(eval_texts, start=1):
        out = model.inference(
            text=text,
            language=language,
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=0.6,
            repetition_penalty=2.2,
            top_k=45,
            top_p=0.75,
            length_penalty=1.0,
        )
        wav = torch.tensor(out["wav"]).unsqueeze(0).cpu()
        out_path = out_dir / f"sample_{idx:02d}.wav"
        torchaudio.save(str(out_path), wav, 24000)
        print(f"[xtts_finetune] Wrote sample: {out_path}")


def main() -> None:
    args = parse_args()
    os.environ["COQUI_TOS_AGREED"] = "1"
    os.environ.setdefault("XTTS_BASE_CACHE_DIR", str((Path("outputs") / "xtts_base_cache").resolve()))

    using_prebuilt_dataset = args.train_csv is not None or args.eval_csv is not None
    if using_prebuilt_dataset:
        if not args.train_csv or not args.eval_csv:
            raise ValueError("When using prebuilt dataset mode, provide both --train_csv and --eval_csv.")
        train_csv = str(Path(args.train_csv).expanduser().resolve())
        eval_csv = str(Path(args.eval_csv).expanduser().resolve())
        if not Path(train_csv).exists() or not Path(eval_csv).exists():
            raise FileNotFoundError("Prebuilt metadata files not found. Check --train_csv / --eval_csv paths.")
        audio_files = []
    else:
        if not args.audio:
            raise ValueError("Provide either --audio ... or both --train_csv and --eval_csv.")
        audio_files = resolve_paths(args.audio)

    if args.out_dir == "output_timestamp":
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(f"outputs/xtts_finetune_{stamp}").resolve()
    else:
        out_dir = Path(args.out_dir).expanduser().resolve()
    dataset_dir = out_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    if using_prebuilt_dataset:
        print(f"[xtts_finetune] Using prebuilt dataset:")
        print(f"[xtts_finetune] train_csv: {train_csv}")
        print(f"[xtts_finetune] eval_csv : {eval_csv}")
        total_secs = _metadata_total_seconds(train_csv) + _metadata_total_seconds(eval_csv)
        print(f"[xtts_finetune] Dataset seconds (from metadata): {total_secs:.2f}")
    else:
        print(f"[xtts_finetune] Audio inputs: {audio_files}")
        print("[xtts_finetune] Step 1/3: Formatting dataset with Whisper transcription...")
        train_csv, eval_csv, total_secs = format_audio_list(audio_files, target_language=args.language, out_path=str(dataset_dir))
        print(f"[xtts_finetune] Dataset seconds: {total_secs:.2f}")
    if total_secs < 120:
        raise RuntimeError("Need at least 120 seconds of speech for reliable fine-tuning.")

    min_chunk_sec, max_chunk_sec = _resolve_chunk_limits(
        args.chunk_profile,
        args.min_chunk_sec,
        args.max_chunk_sec,
        args.max_audio_len_sec,
    )
    if min_chunk_sec is not None or max_chunk_sec is not None:
        apply_chunk_filtering(train_csv, eval_csv, min_chunk_sec, max_chunk_sec, eval_ratio=0.15)

    print("[xtts_finetune] Step 2/3: Training GPT encoder...")
    out_dir = _invalidate_corrupt_base_checkpoint(out_dir)
    max_audio_len = int(args.max_audio_len_sec * 22050)
    config_path, _, vocab_path, trainer_out_path, speaker_ref = train_gpt(
        args.language,
        args.epochs,
        args.batch_size,
        args.grad_accum,
        train_csv,
        eval_csv,
        output_path=str(out_dir),
        max_audio_length=max_audio_len,
        dry_run=args.dry_run,
        precision_mode=args.precision,
        lr=args.lr,
        lr_end=args.lr_end,
        num_loader_workers=args.num_loader_workers,
        num_eval_loader_workers=args.num_eval_loader_workers,
    )

    if args.dry_run:
        manifest = out_dir / "run_manifest.txt"
        with manifest.open("w", encoding="utf-8") as f:
            f.write("dry_run=true\n")
            f.write(f"audio={audio_files}\n")
            f.write(f"language={args.language}\n")
            f.write(f"epochs={args.epochs}\n")
            f.write(f"batch_size={args.batch_size}\n")
            f.write(f"grad_accum={args.grad_accum}\n")
            f.write(f"num_loader_workers={args.num_loader_workers}\n")
            f.write(f"num_eval_loader_workers={args.num_eval_loader_workers}\n")
            f.write(f"max_audio_len_sec={args.max_audio_len_sec}\n")
            f.write(f"chunk_profile={args.chunk_profile}\n")
            f.write(f"min_chunk_sec={min_chunk_sec}\n")
            f.write(f"max_chunk_sec={max_chunk_sec}\n")
            f.write(f"precision={args.precision}\n")
            f.write(f"lr={args.lr}\n")
            f.write(f"lr_end={args.lr_end}\n")
            f.write(f"dataset_train_csv={train_csv}\n")
            f.write(f"dataset_eval_csv={eval_csv}\n")
            f.write(f"trainer_output={trainer_out_path}\n")
            f.write(f"speaker_ref={speaker_ref}\n")
        print(f"[xtts_finetune] Dry run complete. Manifest: {manifest}")
        return

    trainer_run = Path(trainer_out_path).resolve()
    best_model = find_best_model(trainer_run)
    ft_dir = out_dir / "finetuned_model"
    ft_dir.mkdir(parents=True, exist_ok=True)
    cfg_dst = ft_dir / "config.json"
    vocab_dst = ft_dir / "vocab.json"
    model_dst = ft_dir / "best_model.pth"
    shutil.copy2(config_path, cfg_dst)
    shutil.copy2(vocab_path, vocab_dst)
    shutil.copy2(best_model, model_dst)
    print(f"[xtts_finetune] Fine-tuned model dir: {ft_dir}")
    print(f"[xtts_finetune] Speaker ref picked: {speaker_ref}")

    print("[xtts_finetune] Step 3/3: Generating post-train samples...")
    cfg = XttsConfig()
    cfg.load_json(str(cfg_dst))
    model = Xtts.init_from_config(cfg)
    model.load_checkpoint(cfg, checkpoint_path=str(model_dst), vocab_path=str(vocab_dst), use_deepspeed=False)
    if torch.cuda.is_available():
        model.cuda()
    save_inference_samples(model, args.language, speaker_ref, args.eval_text, out_dir / "samples")

    manifest = out_dir / "run_manifest.txt"
    with manifest.open("w", encoding="utf-8") as f:
        f.write(f"audio={audio_files}\n")
        f.write(f"language={args.language}\n")
        f.write(f"epochs={args.epochs}\n")
        f.write(f"batch_size={args.batch_size}\n")
        f.write(f"grad_accum={args.grad_accum}\n")
        f.write(f"num_loader_workers={args.num_loader_workers}\n")
        f.write(f"num_eval_loader_workers={args.num_eval_loader_workers}\n")
        f.write(f"max_audio_len_sec={args.max_audio_len_sec}\n")
        f.write(f"chunk_profile={args.chunk_profile}\n")
        f.write(f"min_chunk_sec={min_chunk_sec}\n")
        f.write(f"max_chunk_sec={max_chunk_sec}\n")
        f.write(f"precision={args.precision}\n")
        f.write(f"lr={args.lr}\n")
        f.write(f"lr_end={args.lr_end}\n")
        f.write(f"dataset_train_csv={train_csv}\n")
        f.write(f"dataset_eval_csv={eval_csv}\n")
        f.write(f"trainer_output={trainer_run}\n")
        f.write(f"fine_tuned_model={model_dst}\n")
        f.write(f"fine_tuned_config={cfg_dst}\n")
        f.write(f"fine_tuned_vocab={vocab_dst}\n")
        f.write(f"speaker_ref={speaker_ref}\n")
    print(f"[xtts_finetune] Manifest: {manifest}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
