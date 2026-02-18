import os
import gc
from pathlib import Path

from trainer import Trainer, TrainerArgs

from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig, XttsAudioConfig
from TTS.utils.manage import ModelManager


def train_gpt(
    language,
    num_epochs,
    batch_size,
    grad_acumm,
    train_csv,
    eval_csv,
    output_path,
    max_audio_length=255995,
    dry_run=False,
    precision_mode="bf16",
    lr=5e-06,
    lr_end=5e-06,
    num_loader_workers=None,
    num_eval_loader_workers=None,
):
    #  Logging parameters
    RUN_NAME = "GPT_XTTS_FT"
    PROJECT_NAME = "XTTS_trainer"
    DASHBOARD_LOGGER = "tensorboard"
    LOGGER_URI = None

    # Set here the path that the checkpoints will be saved. Default: ./run/training/
    OUT_PATH = os.path.join(output_path, "run", "training")

    # Training Parameters
    OPTIMIZER_WD_ONLY_ON_WEIGHTS = True  # for multi-gpu training please make it False
    START_WITH_EVAL = False  # if True it will star with evaluation
    BATCH_SIZE = batch_size  # set here the batch size
    GRAD_ACUMM_STEPS = grad_acumm  # set here the grad accumulation steps


    # Define here the dataset that you want to use for the fine-tuning on.
    config_dataset = BaseDatasetConfig(
        formatter="coqui",
        dataset_name="ft_dataset",
        path=os.path.dirname(train_csv),
        meta_file_train=train_csv,
        meta_file_val=eval_csv,
        language=language,
    )

    # Add here the configs of the datasets
    DATASETS_CONFIG_LIST = [config_dataset]

    # Define the path where XTTS base files are stored.
    # Use a shared cache by default so repeated runs do not redownload 2GB+ assets.
    CHECKPOINTS_OUT_PATH = os.environ.get(
        "XTTS_BASE_CACHE_DIR",
        os.path.join(os.path.expanduser("~"), ".cache", "coqui", "xtts_v2_base"),
    )
    os.makedirs(CHECKPOINTS_OUT_PATH, exist_ok=True)


    # DVAE files
    DVAE_CHECKPOINT_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/dvae.pth"
    MEL_NORM_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/mel_stats.pth"

    # Set the path to the downloaded files
    DVAE_CHECKPOINT = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(DVAE_CHECKPOINT_LINK))
    MEL_NORM_FILE = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(MEL_NORM_LINK))

    # download DVAE files if needed
    if not os.path.isfile(DVAE_CHECKPOINT) or not os.path.isfile(MEL_NORM_FILE):
        print(" > Downloading DVAE files!")
        ModelManager._download_model_files([MEL_NORM_LINK, DVAE_CHECKPOINT_LINK], CHECKPOINTS_OUT_PATH, progress_bar=True)


    # Download XTTS v2.0 checkpoint if needed
    TOKENIZER_FILE_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/vocab.json"
    XTTS_CHECKPOINT_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/model.pth"
    XTTS_CONFIG_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/config.json"

    # XTTS transfer learning parameters: You we need to provide the paths of XTTS model checkpoint that you want to do the fine tuning.
    TOKENIZER_FILE = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(TOKENIZER_FILE_LINK))  # vocab.json file
    XTTS_CHECKPOINT = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(XTTS_CHECKPOINT_LINK))  # model.pth file
    XTTS_CONFIG_FILE = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(XTTS_CONFIG_LINK))  # config.json file

    # download XTTS v2.0 files if needed
    if not os.path.isfile(TOKENIZER_FILE) or not os.path.isfile(XTTS_CHECKPOINT):
        print(" > Downloading XTTS v2.0 files!")
        ModelManager._download_model_files(
            [TOKENIZER_FILE_LINK, XTTS_CHECKPOINT_LINK, XTTS_CONFIG_LINK], CHECKPOINTS_OUT_PATH, progress_bar=True
        )

    # init args and config
    model_args = GPTArgs(
        max_conditioning_length=132300,  # 6 secs
        min_conditioning_length=66150,  # 3 secs
        debug_loading_failures=False,
        max_wav_length=max_audio_length,  # ~11.6 seconds
        max_text_length=200,
        mel_norm_file=MEL_NORM_FILE,
        dvae_checkpoint=DVAE_CHECKPOINT,
        xtts_checkpoint=XTTS_CHECKPOINT,  # checkpoint path of the model that you want to fine-tune
        tokenizer_file=TOKENIZER_FILE,
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True,
        gpt_use_perceiver_resampler=True,
    )
    # define audio config
    audio_config = XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000)
    # training parameters config
    mixed_precision = precision_mode in ["fp16", "bf16"]
    if precision_mode == "fp16":
        trainer_precision = "fp16"
    elif precision_mode == "bf16":
        trainer_precision = "bf16"
    else:
        trainer_precision = "fp16"  # ignored when mixed_precision=False

    # If lr_end is lower than lr, use cosine decay over epochs.
    use_lr_decay = lr_end is not None and lr_end < lr
    lr_scheduler_name = "CosineAnnealingLR" if use_lr_decay else None
    lr_scheduler_params = {"T_max": max(1, num_epochs), "eta_min": lr_end} if use_lr_decay else {}

    if num_loader_workers is None:
        # Windows + large tensors can hit shared file mapping limits (WinError 1455).
        num_loader_workers = 0 if os.name == "nt" else 4
    if num_eval_loader_workers is None:
        num_eval_loader_workers = num_loader_workers

    config = GPTTrainerConfig(
        epochs=num_epochs,
        output_path=OUT_PATH,
        model_args=model_args,
        run_name=RUN_NAME,
        project_name=PROJECT_NAME,
        run_description="""
            GPT XTTS training
            """,
        dashboard_logger=DASHBOARD_LOGGER,
        logger_uri=LOGGER_URI,
        audio=audio_config,
        batch_size=BATCH_SIZE,
        batch_group_size=48,
        eval_batch_size=BATCH_SIZE,
        num_loader_workers=num_loader_workers,
        num_eval_loader_workers=num_eval_loader_workers,
        eval_split_max_size=256,
        print_step=50,
        plot_step=100,
        log_model_step=100 if not dry_run else 0,
        save_step=1000,
        save_n_checkpoints=1,
        save_checkpoints=not dry_run,
        # target_loss="loss",
        print_eval=not dry_run,
        run_eval=not dry_run,
        # Optimizer values like tortoise, pytorch implementation with modifications to not apply WD to non-weight parameters.
        optimizer="AdamW",
        optimizer_wd_only_on_weights=OPTIMIZER_WD_ONLY_ON_WEIGHTS,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
        lr=lr,  # learning rate
        # Memory/stability settings for consumer GPUs (e.g. RTX 40xx 16GB):
        # bf16 is typically more stable than fp16 for XTTS GPT fine-tuning.
        mixed_precision=mixed_precision,
        precision=trainer_precision,
        use_grad_scaler=(precision_mode == "fp16"),
        allow_tf32=True,
        lr_scheduler=lr_scheduler_name,
        lr_scheduler_params=lr_scheduler_params,
        test_sentences=[],
    )

    # init the model from config
    model = GPTTrainer.init_from_config(config)

    # load training samples
    train_samples, eval_samples = load_tts_samples(
        DATASETS_CONFIG_LIST,
        eval_split=True,
        eval_split_max_size=config.eval_split_max_size,
        eval_split_size=config.eval_split_size,
    )

    # init the trainer and 🚀
    trainer = Trainer(
        TrainerArgs(
            restore_path=None,  # xtts checkpoint is restored via xtts_checkpoint key so no need of restore it using Trainer restore_path parameter
            skip_train_epoch=False,
            start_with_eval=START_WITH_EVAL,
            grad_accum_steps=GRAD_ACUMM_STEPS,
        ),
        config,
        output_path=OUT_PATH,
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )
    fit_error = None
    try:
        trainer.fit()
    except Exception as e:
        # On Windows, cleanup after an OOM can fail due to file locks and mask the real root-cause.
        fit_error = e
        print(f" > Trainer exited with error: {e}")
        print(" > Checking whether a usable checkpoint already exists...")

    trainer_out_path = trainer.output_path

    # get the longest text audio file to use as speaker reference
    samples_len = [len(item["text"].split(" ")) for item in train_samples]
    longest_text_idx = samples_len.index(max(samples_len))
    speaker_ref = train_samples[longest_text_idx]["audio_file"]

    if dry_run:
        if fit_error is not None:
            raise fit_error
        # Dry-run explicitly avoids saving model checkpoints.
        del model, trainer, train_samples, eval_samples
        gc.collect()
        return XTTS_CONFIG_FILE, None, TOKENIZER_FILE, trainer_out_path, speaker_ref

    # If training crashed but produced a checkpoint, keep going so caller can still use it.
    run_path = Path(trainer_out_path)
    best_candidates = sorted(run_path.glob("best_model*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    if fit_error is not None:
        if best_candidates:
            print(f" > Recovered checkpoint after error: {best_candidates[0]}")
        else:
            raise fit_error

    # Keep only the most recent best checkpoint to save disk space.
    if len(best_candidates) > 1:
        keep = best_candidates[0]
        for stale in best_candidates[1:]:
            try:
                stale.unlink()
            except OSError:
                pass
        print(f" > Keeping latest best checkpoint only: {keep}")

    # deallocate VRAM and RAM
    del model, trainer, train_samples, eval_samples
    gc.collect()

    return XTTS_CONFIG_FILE, XTTS_CHECKPOINT, TOKENIZER_FILE, trainer_out_path, speaker_ref
