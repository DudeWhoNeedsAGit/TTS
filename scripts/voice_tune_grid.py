import argparse
import os
from pathlib import Path
from typing import Dict, List

import torch
from TTS.api import TTS


PROFILES: List[Dict] = [
    {
        "name": "balanced",
        "speed": 1.00,
        "temperature": 0.65,
        "top_p": 0.80,
        "top_k": 50,
        "repetition_penalty": 2.0,
        "length_penalty": 1.0,
    },
    {
        "name": "stable",
        "speed": 0.98,
        "temperature": 0.58,
        "top_p": 0.75,
        "top_k": 50,
        "repetition_penalty": 2.3,
        "length_penalty": 1.0,
    },
    {
        "name": "natural",
        "speed": 1.00,
        "temperature": 0.72,
        "top_p": 0.90,
        "top_k": 60,
        "repetition_penalty": 1.9,
        "length_penalty": 1.0,
    },
    {
        "name": "calm",
        "speed": 0.95,
        "temperature": 0.60,
        "top_p": 0.78,
        "top_k": 50,
        "repetition_penalty": 2.2,
        "length_penalty": 1.0,
    },
    {
        "name": "energetic",
        "speed": 1.04,
        "temperature": 0.78,
        "top_p": 0.92,
        "top_k": 70,
        "repetition_penalty": 1.8,
        "length_penalty": 1.0,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate multiple XTTS voice variants for quick A/B testing.")
    parser.add_argument("--text", required=True, help="Text to synthesize for all variants.")
    parser.add_argument(
        "--speaker_wav",
        required=True,
        nargs="+",
        help="One or more reference voice files.",
    )
    parser.add_argument("--language", default="en", help="Language code. Example: en, es, fr, de.")
    parser.add_argument("--out_dir", default="outputs/voice_tune", help="Directory for generated variant WAV files.")
    parser.add_argument(
        "--model_name",
        default="tts_models/multilingual/multi-dataset/xtts_v2",
        help="Coqui XTTS model name.",
    )
    parser.add_argument("--split_sentences", action="store_true", help="Enable sentence splitting.")
    parser.add_argument("--agree_cpml", action="store_true", help="Acknowledge CPML for XTTS downloads.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    return parser.parse_args()


def validate_paths(paths: List[str]) -> List[str]:
    resolved: List[str] = []
    for p in paths:
        path = Path(p).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Reference audio not found: {path}")
        resolved.append(str(path))
    return resolved


def main() -> None:
    args = parse_args()
    refs = validate_paths(args.speaker_wav)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if "xtts" in args.model_name.lower() and args.agree_cpml:
        os.environ["COQUI_TOS_AGREED"] = "1"

    use_gpu = torch.cuda.is_available() and not args.cpu
    device = "cuda" if use_gpu else "cpu"
    print(f"[voice_tune_grid] Device: {device}")
    if use_gpu:
        print(f"[voice_tune_grid] GPU: {torch.cuda.get_device_name(0)}")

    tts = TTS(args.model_name).to(device)
    manifest_path = out_dir / "manifest.txt"

    with manifest_path.open("w", encoding="utf-8") as manifest:
        manifest.write("voice tune grid outputs\n")
        manifest.write(f"text={args.text}\n")
        manifest.write(f"language={args.language}\n")
        manifest.write(f"refs={refs}\n\n")
        for idx, profile in enumerate(PROFILES, start=1):
            out_file = out_dir / f"{idx:02d}_{profile['name']}.wav"
            wav = tts.tts(
                text=args.text,
                speaker_wav=refs,
                language=args.language,
                split_sentences=args.split_sentences,
                speed=profile["speed"],
                temperature=profile["temperature"],
                top_p=profile["top_p"],
                top_k=profile["top_k"],
                repetition_penalty=profile["repetition_penalty"],
                length_penalty=profile["length_penalty"],
            )
            tts.synthesizer.save_wav(wav=wav, path=str(out_file))
            print(f"[voice_tune_grid] Wrote: {out_file.name}")
            manifest.write(f"{out_file.name}: {profile}\n")

    print(f"[voice_tune_grid] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
