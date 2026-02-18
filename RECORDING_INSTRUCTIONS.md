# Recording Instructions For Voice Fine-Tuning

This guide is for building a high-quality personal voice dataset for XTTS fine-tuning.

## 1) Recording setup

- Record in a quiet room with stable background noise.
- Use one mic and one position only (same distance/angle every session).
- Keep input gain fixed across sessions.
- Preferred format: WAV, mono, 24 kHz or 48 kHz.
- Avoid clipping. Peaks should stay below 0 dBFS.

## 2) Session structure

- Record in blocks of 10-15 minutes.
- Take short breaks between blocks.
- Target total clean speech: 45-120 minutes.
- Aim for natural speaking style (not over-acted).

## 3) What to read

Use a mix so the model learns your pronunciation, rhythm, and assistant-style delivery:

1. Assistant commands and confirmations (home automation style).
2. Numbers, dates, times, currencies, measurements.
3. Questions and follow-up prompts.
4. Neutral conversational lines.
5. Proper names and location names you often use.

Use the provided prompt pack:
- `data/prompts/voice_prompts_en.txt`
  - Includes both English and a German section.

## 4) Online text sources (safe)

Only use text you are allowed to read/redistribute for training.

- Project Gutenberg (public domain books): https://gutenberg.org/
- Harvard Sentences (phonetically balanced lists): https://www.cs.columbia.edu/~hgs/audio/harvard.html
- Standard Ebooks (public domain, cleaned formatting): https://standardebooks.org/

Important:
- Do not record modern copyrighted book pages unless you have permission.
- Public-domain text is the safest default.

## 5) Recommended recording targets

- Clip duration target after segmentation: mostly 2.5s-6.0s.
- Keep sentence length moderate (about 6-20 words).
- Avoid repeated identical lines too many times.

## 6) Quality checklist while recording

Reject takes with:
- mouth clicks, pops, clipping, sudden noise bursts
- incomplete words, restarts, or mumbled phrases
- heavy room echo or changing mic distance

Keep takes with:
- clean starts/ends
- clear articulation
- consistent loudness and pace

## 7) Build dataset from your recordings

Example (folder + existing source file):

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\build_voice_dataset.py --audio ".\recordings" ".\ch1_original.mp3" --language en --speaker_name me --out_dir "output_timestamp" --min_sec 2.5 --max_sec 6.0 --min_rms_db -40 --max_silence_ratio 0.45 --silence_db -45 --dedupe_text --prune_unused_wavs
```

Outputs:
- `metadata_train.csv`
- `metadata_eval.csv`
- `qc_report.csv`
- `dataset_manifest.json`

## 8) Fine-tune using curated metadata

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $ds='C:\genAI\TTS\outputs\voice_dataset_YYYYMMDD_HHMMSS'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --train_csv "$ds\metadata_train.csv" --eval_csv "$ds\metadata_eval.csv" --language en --out_dir "output_timestamp" --epochs 4 --batch_size 1 --grad_accum 12 --num_loader_workers 0 --num_eval_loader_workers 0 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short
```

## 9) Practical best practice

- Do one 2-epoch dry run first and listen to output.
- Then run a real 4-epoch pass with same stable settings.
- Compare against previous best model with same eval text.
- Iterate by improving data quality before increasing epochs.

## 10) Share as WhatsApp voice message (optional)

If file attachments do not play correctly in WhatsApp, route generated audio through a virtual mic.

1. Install VB-CABLE.
2. Set player output device to `CABLE Input`.
3. In WhatsApp mic settings, select `CABLE Output`.
4. Start recording voice message in WhatsApp and play your generated WAV.

This produced reliable playback in this project.
