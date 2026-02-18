# Voice Customization Workflow

This repo is now set for GPU inference (`torch+cu121` in `venv`).

## 1) Prepare reference audio
- Record 20-90 seconds of your clean voice.
- Use a quiet room and steady mic distance.
- Prefer WAV, mono, 16 kHz or 24 kHz.
- Avoid music, reverb, clipping, and overlapping speakers.

You can also provide multiple short files instead of one long file.

## 2) Clone your voice (XTTS-v2)
Run from `c:\genAI\TTS`:

```powershell
.\venv\Scripts\python.exe .\scripts\voice_clone.py `
  --text "Hello, this is my custom home assistant voice." `
  --speaker_wav "C:\path\to\my_voice.wav" `
  --language en `
  --agree_cpml `
  --out ".\outputs\my_voice_en.wav"
```

Multiple references:

```powershell
.\venv\Scripts\python.exe .\scripts\voice_clone.py `
  --text "Testing with multiple references." `
  --speaker_wav "C:\voices\a.wav" "C:\voices\b.wav" "C:\voices\c.wav" `
  --language en `
  --agree_cpml `
  --out ".\outputs\my_voice_multi.wav"
```

## 3) Tune style/quality
- `--speed`: Keep in `0.9-1.1` for best quality.
- `--split_sentences`: Use for long prompts; disable for stronger global coherence.
- Reference quality matters more than text prompt tricks.

## 4) Generate multiple candidates in one run

```powershell
.\venv\Scripts\python.exe .\scripts\voice_tune_grid.py `
  --text "Good morning. Your calendar is clear until 2 PM." `
  --speaker_wav "C:\path\to\my_voice.wav" `
  --language en `
  --agree_cpml `
  --out_dir ".\outputs\voice_tune"
```

This creates 5 files (`balanced`, `stable`, `natural`, `calm`, `energetic`) and a manifest at:
- `outputs/voice_tune/manifest.txt`

## 5) Reuse in assistant loop
Keep one or more best reference files and call `scripts/voice_clone.py` from your assistant backend.
