import argparse
from pathlib import Path

import torch
import torchaudio

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a fine-tuned XTTS checkpoint.")
    parser.add_argument("--config", required=True, help="Path to fine-tuned config.json")
    parser.add_argument("--checkpoint", required=True, help="Path to fine-tuned best_model.pth")
    parser.add_argument("--vocab", required=True, help="Path to fine-tuned vocab.json")
    parser.add_argument("--speaker_wav", required=True, help="Reference audio file for speaker conditioning")
    parser.add_argument("--language", default="en", help="Language code, e.g. en, es, fr")
    parser.add_argument("--out_dir", required=True, help="Output directory for generated wav files")
    parser.add_argument(
        "--text",
        nargs="+",
        required=True,
        help="One or more text prompts. Pass multiple values to generate multiple files.",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.75)
    parser.add_argument("--top_k", type=int, default=45)
    parser.add_argument("--repetition_penalty", type=float, default=2.2)
    parser.add_argument("--length_penalty", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Path(args.config).expanduser().resolve()
    ckpt = Path(args.checkpoint).expanduser().resolve()
    vocab = Path(args.vocab).expanduser().resolve()
    speaker_wav = Path(args.speaker_wav).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    config = XttsConfig()
    config.load_json(str(cfg))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_path=str(ckpt), vocab_path=str(vocab), use_deepspeed=False)
    if torch.cuda.is_available():
        model.cuda()

    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=str(speaker_wav))

    for i, text in enumerate(args.text, start=1):
        out = model.inference(
            text=text,
            language=args.language,
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            length_penalty=args.length_penalty,
        )
        wav = torch.tensor(out["wav"]).unsqueeze(0).cpu()
        out_path = out_dir / f"dialect_{i:02d}.wav"
        torchaudio.save(str(out_path), wav, 24000)
        print(out_path)


if __name__ == "__main__":
    main()
