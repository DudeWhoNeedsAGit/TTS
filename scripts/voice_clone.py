import argparse
from pathlib import Path
from typing import List

import torch
from TTS.api import TTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clone a voice with XTTS-v2 and save a WAV output.")
    parser.add_argument(
        "--text",
        required=True,
        help="Text to synthesize.",
    )
    parser.add_argument(
        "--speaker_wav",
        required=True,
        nargs="+",
        help="One or more reference audio files for the target voice.",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language code for generated speech. Example: en, es, fr, de.",
    )
    parser.add_argument(
        "--out",
        default="voice_custom.wav",
        help="Output WAV path.",
    )
    parser.add_argument(
        "--model_name",
        default="tts_models/multilingual/multi-dataset/xtts_v2",
        help="Coqui model name.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference even when CUDA is available.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech rate multiplier. Keep near 1.0 for best quality.",
    )
    parser.add_argument(
        "--split_sentences",
        action="store_true",
        help="Enable sentence splitting to support long text.",
    )
    parser.add_argument(
        "--agree_cpml",
        action="store_true",
        help="Acknowledge Coqui Public Model License terms when downloading XTTS-family models.",
    )
    parser.add_argument("--temperature", type=float, default=0.65, help="Sampling temperature.")
    parser.add_argument("--top_p", type=float, default=0.8, help="Nucleus sampling p.")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling value.")
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=2.0,
        help="Penalty to reduce repeated sounds/phrases.",
    )
    parser.add_argument(
        "--length_penalty",
        type=float,
        default=1.0,
        help="Decoder length penalty.",
    )
    return parser.parse_args()


def validate_paths(paths: List[str]) -> List[str]:
    resolved = []
    for p in paths:
        path = Path(p).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Reference audio not found: {path}")
        resolved.append(str(path))
    return resolved


def main() -> None:
    args = parse_args()
    speaker_refs = validate_paths(args.speaker_wav)
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    use_gpu = torch.cuda.is_available() and not args.cpu
    device = "cuda" if use_gpu else "cpu"
    print(f"[voice_clone] Device: {device}")
    if use_gpu:
        print(f"[voice_clone] GPU: {torch.cuda.get_device_name(0)}")

    # XTTS-family downloads require explicit CPML acknowledgment.
    if "xtts" in args.model_name.lower() and args.agree_cpml:
        import os

        os.environ["COQUI_TOS_AGREED"] = "1"

    tts = TTS(args.model_name).to(device)
    wav = tts.tts(
        text=args.text,
        speaker_wav=speaker_refs,
        language=args.language,
        speed=args.speed,
        split_sentences=args.split_sentences,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        length_penalty=args.length_penalty,
    )
    tts.synthesizer.save_wav(wav=wav, path=str(out_path))
    print(f"[voice_clone] Wrote: {out_path}")


if __name__ == "__main__":
    main()
