# Commands Only (Windows PowerShell)

## Setup

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install "faster-whisper>=1.0.3"
```

```powershell
.\venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Quick Clone

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\voice_clone.py --text "Hello, this is my assistant voice test." --speaker_wav ".\ch1_original.mp3" --language en --agree_cpml --out ".\outputs\voice_quick.wav"
```

## Tune Grid (5 variants)

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\voice_tune_grid.py --text "Good morning. I am ready to help." --speaker_wav ".\ch1_original.mp3" --language en --agree_cpml --out_dir ".\outputs\voice_tune"
```

## Curate Refs

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\curate_voice_refs.py --input ".\ch1_original.mp3" --out_dir ".\outputs\curated_refs_ch1" --max_clips 10 --target_secs 8 --min_secs 4 --max_secs 11 --top_db 28
```

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $refs = Get-ChildItem .\outputs\curated_refs_ch1\ref_*.wav | ForEach-Object { $_.FullName }; .\venv\Scripts\python.exe .\scripts\voice_tune_grid.py --text "Hello. This is your upgraded assistant voice clone test." --speaker_wav $refs --language en --agree_cpml --out_dir ".\outputs\voice_tune_curated"
```

## Build Curated Training Dataset (from raw recordings)

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\build_voice_dataset.py --audio ".\recordings" ".\ch1_original.mp3" --language en --speaker_name me --out_dir "output_timestamp" --min_sec 2.5 --max_sec 6.0 --min_rms_db -40 --max_silence_ratio 0.45 --silence_db -45 --dedupe_text --prune_unused_wavs
```

## Build Curated Training Dataset (German example)

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\build_voice_dataset.py --audio ".\data\prompts\de_prompts_additional.wav" --language de --speaker_name me_de --out_dir "output_timestamp" --min_sec 1.5 --max_sec 8.0 --min_rms_db -50 --max_silence_ratio 0.70 --silence_db -55 --min_text_chars 4
```

## XTTS Fine-Tune (Real)

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --audio ".\ch1_original.mp3" --language en --out_dir "output_timestamp" --epochs 4 --batch_size 1 --grad_accum 12 --num_loader_workers 0 --num_eval_loader_workers 0 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short
```

## XTTS Fine-Tune (Real, from curated dataset metadata)

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $ds='C:\genAI\TTS\outputs\voice_dataset_20260218_120000'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --train_csv "$ds\metadata_train.csv" --eval_csv "$ds\metadata_eval.csv" --language en --out_dir "output_timestamp" --epochs 4 --batch_size 1 --grad_accum 12 --num_loader_workers 0 --num_eval_loader_workers 0 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short
```

## XTTS Fine-Tune (Dry-Run)

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; .\venv\Scripts\python.exe .\scripts\xtts_finetune.py --audio ".\ch1_original.mp3" --language en --out_dir "output_timestamp" --epochs 2 --batch_size 1 --grad_accum 12 --num_loader_workers 0 --num_eval_loader_workers 0 --lr 1e-05 --lr_end 5e-06 --precision bf16 --max_audio_len_sec 4 --chunk_profile short --dry_run
```

## TensorBoard

```powershell
$run='C:\genAI\TTS\outputs\xtts_finetune_20260217_195607'; .\venv\Scripts\python.exe -m tensorboard.main --logdir "$run\run\training" --host 127.0.0.1 --port 6006
```

## Inference From Fine-Tuned Model

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $run='C:\genAI\TTS\outputs\xtts_finetune_20260217_195607'; .\venv\Scripts\python.exe .\scripts\xtts_infer_finetuned.py --config "$run\finetuned_model\config.json" --checkpoint "$run\finetuned_model\best_model.pth" --vocab "$run\finetuned_model\vocab.json" --speaker_wav "$run\dataset\wavs\ch1_original_00000039.wav" --language en --out_dir "$run\dialect_eval" --text "Good morning. I am ready to help." "Set a reminder for seven thirty and dim the living room lights." "I can hear a bit of gravel in my voice and keep the same accent."
```
