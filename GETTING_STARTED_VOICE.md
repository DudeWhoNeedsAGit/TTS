# Getting Started: Custom Voice (Windows + RTX 4060 Ti)

This guide is the fastest path in this repo to:
1. Clone your voice.
2. Tune multiple variants.
3. Fine-tune XTTS for stronger dialect/rasp similarity.

All commands assume:
- Working directory: `c:\genAI\TTS`
- Python env: `.\venv\Scripts\python.exe`

## 0) Copy/Paste Commands (Self-Contained)

Every command below is runnable as-is in a new PowerShell session.

Quick clone:

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\voice_clone.py --text "Hello, this is my assistant voice test." --speaker_wav ".\ch1_original.mp3" --language en --agree_cpml --out ".\outputs\voice_quick.wav"
```

Tune grid (5 variants):

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\voice_tune_grid.py --text "Good morning. I am ready to help." --speaker_wav ".\ch1_original.mp3" --language en --agree_cpml --out_dir ".\outputs\voice_tune"
```

Fine-tune (real run):

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --audio ".\ch1_original.mp3" --language en --out_dir "output_timestamp" --epochs 4 --batch_size 1 --grad_accum 12 --num_loader_workers 0 --num_eval_loader_workers 0 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short
```

Fine-tune (dry-run):

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --audio ".\ch1_original.mp3" --language en --out_dir "output_timestamp" --epochs 2 --batch_size 1 --grad_accum 12 --num_loader_workers 0 --num_eval_loader_workers 0 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short --dry_run
```

Build curated training dataset from raw recordings:

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\build_voice_dataset.py --audio ".\recordings" ".\ch1_original.mp3" --language en --speaker_name me --out_dir "output_timestamp" --min_sec 2.5 --max_sec 6.0 --min_rms_db -40 --max_silence_ratio 0.45 --silence_db -45 --dedupe_text --prune_unused_wavs
```

German dataset example:

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\build_voice_dataset.py --audio ".\data\prompts\de_prompts_additional.wav" --language de --speaker_name me_de --out_dir "output_timestamp" --min_sec 1.5 --max_sec 8.0 --min_rms_db -50 --max_silence_ratio 0.70 --silence_db -55 --min_text_chars 4
```

## 1) One-time setup

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install "faster-whisper>=1.0.3"
```

Verify GPU:

```powershell
.\venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 2) Quick clone (single output)

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

.\venv\Scripts\python.exe .\scripts\voice_clone.py `
  --text "Hello, this is my assistant voice test." `
  --speaker_wav ".\ch1_original.mp3" `
  --language en `
  --agree_cpml `
  --out ".\outputs\voice_quick.wav"
```

## 3) Generate 5 tuning variants

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

.\venv\Scripts\python.exe .\scripts\voice_tune_grid.py `
  --text "Good morning. I am ready to help." `
  --speaker_wav ".\ch1_original.mp3" `
  --language en `
  --agree_cpml `
  --out_dir ".\outputs\voice_tune"
```

Outputs:
- `outputs/voice_tune/01_balanced.wav`
- `outputs/voice_tune/02_stable.wav`
- `outputs/voice_tune/03_natural.wav`
- `outputs/voice_tune/04_calm.wav`
- `outputs/voice_tune/05_energetic.wav`

## 4) Improve similarity with curated refs

Extract cleaner 4-10s reference clips first:

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

.\venv\Scripts\python.exe .\scripts\curate_voice_refs.py `
  --input ".\ch1_original.mp3" `
  --out_dir ".\outputs\curated_refs_ch1" `
  --max_clips 10 `
  --target_secs 8 `
  --min_secs 4 `
  --max_secs 11 `
  --top_db 28
```

Then run tuning from all curated clips:

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

$refs = Get-ChildItem .\outputs\curated_refs_ch1\ref_*.wav | ForEach-Object { $_.FullName }
.\venv\Scripts\python.exe .\scripts\voice_tune_grid.py `
  --text "Hello. This is your upgraded assistant voice clone test." `
  --speaker_wav $refs `
  --language en `
  --agree_cpml `
  --out_dir ".\outputs\voice_tune_curated"
```

## 4.5) Build training dataset from your recordings (recommended)

Use this when you have multiple mic recordings and want stronger fine-tune quality.
It auto-segments + transcribes, then applies QC filters and exports clean metadata files.

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\build_voice_dataset.py --audio ".\recordings" ".\ch1_original.mp3" --language en --speaker_name me --out_dir "output_timestamp" --min_sec 2.5 --max_sec 6.0 --min_rms_db -40 --max_silence_ratio 0.45 --silence_db -45 --dedupe_text --prune_unused_wavs
```

Expected artifacts:
- `outputs/voice_dataset_<timestamp>/metadata_train.csv`
- `outputs/voice_dataset_<timestamp>/metadata_eval.csv`
- `outputs/voice_dataset_<timestamp>/qc_report.csv`
- `outputs/voice_dataset_<timestamp>/dataset_manifest.json`

Train directly from curated metadata (skip Whisper re-formatting in fine-tune step):

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $ds='C:\genAI\TTS\outputs\voice_dataset_20260218_120000'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --train_csv "$ds\metadata_train.csv" --eval_csv "$ds\metadata_eval.csv" --language en --out_dir "output_timestamp" --epochs 4 --batch_size 1 --grad_accum 12 --num_loader_workers 0 --num_eval_loader_workers 0 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short
```

## 5) Fine-tune XTTS (best for dialect + rasp)

For RTX 4060 Ti 16GB, use memory-safe settings first:

Set runtime envs once per PowerShell session:

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
```

Minimal sensible-default command:

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --audio ".\ch1_original.mp3"
```

Minimal dry-run:

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --audio ".\ch1_original.mp3" --dry_run
```

Advanced explicit command (equivalent to defaults):

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

.\venv\Scripts\python.exe .\scripts\xtts_finetune.py `
  --audio ".\ch1_original.mp3" `
  --language en `
  --out_dir "output_timestamp" `
  --epochs 4 `
  --batch_size 1 `
  --grad_accum 12 `
  --lr 1e-05 `
  --lr_end 5e-06 `
  --precision bf16 `
  --max_audio_len_sec 4 `
  --chunk_profile short
```

If you see `expandable_segments not supported on this platform`, it is a non-fatal Windows warning.
With `output_timestamp`, each run creates a fresh folder like `outputs/xtts_finetune_20260217_194000`.
XTTS base files are cached in `outputs/xtts_base_cache`, so only the first run should download them.
Normal mode keeps only the most recent `best_model*.pth` checkpoint in each run folder.

One-liner start commands:

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --audio ".\ch1_original.mp3" --language en --out_dir "output_timestamp" --epochs 4 --batch_size 1 --grad_accum 12 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short
```

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --audio ".\ch1_original.mp3" --language en --out_dir "output_timestamp" --epochs 2 --batch_size 1 --grad_accum 12 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short --dry_run
```

Dry run (no model checkpoints saved):

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --audio ".\ch1_original.mp3" --language en --out_dir "output_timestamp" --epochs 2 --batch_size 1 --grad_accum 12 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short --dry_run
```

Expected outputs after success:
- `outputs/xtts_finetune_<timestamp>/finetuned_model/best_model.pth`
- `outputs/xtts_finetune_<timestamp>/finetuned_model/config.json`
- `outputs/xtts_finetune_<timestamp>/finetuned_model/vocab.json`
- `outputs/xtts_finetune_<timestamp>/samples/sample_01.wav` (and more)
- `outputs/xtts_finetune_<timestamp>/run_manifest.txt`

## 6) Troubleshooting

- `CUDA out of memory`:
  - Keep `--batch_size 1`
  - Lower `--max_audio_len_sec` first (e.g. `4`, then `3` if needed)
  - `--grad_accum` changes effective batch size, but does **not** significantly lower per-step VRAM.
- `Couldn't open shared file mapping ... error code: 1455` (Windows):
  - Set dataloader workers to 0:
    - `--num_loader_workers 0 --num_eval_loader_workers 0`
  - This avoids Windows shared-memory handle pressure during long runs.
- `loss: nan` from step 0:
  - Use `--precision bf16` (recommended default in this repo now).
  - If NaNs persist, try `--precision fp32` for debugging stability.
  - `fp16` can be faster but is more fragile for this XTTS GPT fine-tune path.
- Occasional NaN later in training:
  - The trainer now skips non-finite batches instead of poisoning full-epoch metrics.
  - If this happens frequently, reduce `--lr` and/or `--max_audio_len_sec`.
- Slow loss decrease:
  - Increase `--lr` gradually: `5e-06 -> 1e-05 -> 2e-05`.
  - Use `--lr_end 5e-06` to decay from a higher start LR to a safer final LR.
  - Avoid large jumps (for example `5e-04`) because divergence risk is very high.
- XTTS CPML prompt in non-interactive runs:
  - Always pass `--agree_cpml` for clone/tune scripts.
- `libiomp5md.dll already initialized`:
  - Set `KMP_DUPLICATE_LIB_OK=TRUE` as shown above.

## 7) Performance tuning

Use this section when you need better stability, speed, or similarity.

Training presets:
- Stability-first (least OOM risk):
  - `--batch_size 1 --grad_accum 12 --max_audio_len_sec 3 --chunk_profile short`
- Balanced:
  - `--batch_size 1 --grad_accum 12 --max_audio_len_sec 4 --chunk_profile short`
- Similarity-first (higher risk of OOM):
  - `--batch_size 1 --grad_accum 12 --max_audio_len_sec 5 --chunk_profile balanced`

Runtime env (Windows):

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:128'
```

What each knob does:
- `max_audio_len_sec`:
  - Biggest VRAM lever. Lower value reduces sequence length and memory spikes.
- `batch_size`:
  - Directly changes per-step VRAM. Keep at `1` on 16GB for XTTS fine-tune.
- `grad_accum`:
  - Increases effective batch size across steps, but does not materially reduce peak VRAM.
- `epochs`:
  - Quality usually improves early; if training is unstable, run fewer epochs and evaluate.

Inference performance tips:
- For faster generation, use shorter prompts and `split_sentences` where acceptable.
- For higher speaker similarity, prefer multiple curated refs (4-10s each) over one long noisy file.
- Reuse the same curated refs for all A/B comparisons to make results comparable.

## 8) Recommended workflow

1. `voice_clone.py` for a quick baseline.
2. `curate_voice_refs.py` + `voice_tune_grid.py` to improve similarity.
3. `build_voice_dataset.py` when you have multiple raw mic sessions.
4. `xtts_finetune.py` for strongest dialect/rasp retention.

## 9) Inference from fine-tuned best model

One-liner (replace the run folder timestamp as needed):

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $run='C:\genAI\TTS\outputs\xtts_finetune_20260217_195607'; .\venv\Scripts\python.exe .\scripts\xtts_infer_finetuned.py --config "$run\finetuned_model\config.json" --checkpoint "$run\finetuned_model\best_model.pth" --vocab "$run\finetuned_model\vocab.json" --speaker_wav "$run\dataset\wavs\ch1_original_00000039.wav" --language en --out_dir "$run\dialect_eval" --text "Good morning. I am ready to help." "Set a reminder for seven thirty and dim the living room lights." "I can hear a bit of gravel in my voice and keep the same accent."
```

Outputs:
- `outputs/xtts_finetune_<timestamp>/dialect_eval/dialect_01.wav`
- `outputs/xtts_finetune_<timestamp>/dialect_eval/dialect_02.wav`
- `outputs/xtts_finetune_<timestamp>/dialect_eval/dialect_03.wav`

## 9.5) WhatsApp voice-message handoff

When direct file paste/upload has playback issues, use VB-CABLE live routing:
1. Player output -> `CABLE Input`
2. WhatsApp microphone -> `CABLE Output`
3. Record in WhatsApp while playing generated WAV

## 10) Experiment Guide (Safer Convergence)

Goal:
- Improve dialect/rasp similarity while avoiding OOM/NaN and overfitting.

Suggested sequence:
1. Stability dry-run with short chunks.
2. Real run with same stable settings.
3. Evaluate A/B against previous best model.

Dry-run one-liner (short chunk profile):

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --audio ".\ch1_original.mp3" --language en --out_dir "output_timestamp" --epochs 2 --batch_size 1 --grad_accum 12 --num_loader_workers 0 --num_eval_loader_workers 0 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short --dry_run
```

Real run one-liner (short chunk profile):

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --audio ".\ch1_original.mp3" --language en --out_dir "output_timestamp" --epochs 4 --batch_size 1 --grad_accum 12 --num_loader_workers 0 --num_eval_loader_workers 0 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short
```

Notes:
- `--chunk_profile short` applies post-filtering to keep mostly `2.5-6.0s` chunks.
- Chunk max is now auto-capped by `--max_audio_len_sec` to avoid eval-sample drops from length mismatch.
- Use `--min_chunk_sec` / `--max_chunk_sec` to override profile limits.
- For this GPU, shorter chunk caps (`max_audio_len_sec=4`) are the safest.

## 11) Documented Outcomes (Current Project)

- Run: `outputs/xtts_finetune_20260217_195152`
  - Result: `loss=nan` from step 0 (diverged).
  - Likely cause: fp16 instability on this data/settings.
  - Action taken: switched default precision to `bf16`.

- Run: `outputs/xtts_finetune_20260217_195607`
  - Result: converged and produced best checkpoint.
  - Best model path:
    - `outputs/xtts_finetune_20260217_195607/finetuned_model/best_model.pth`
  - Inference outputs:
    - `outputs/xtts_finetune_20260217_195607/dialect_eval/dialect_01.wav`
    - `outputs/xtts_finetune_20260217_195607/dialect_eval/dialect_02.wav`
    - `outputs/xtts_finetune_20260217_195607/dialect_eval/dialect_03.wav`
