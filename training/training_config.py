# -*- coding: utf-8 -*-
"""Shared configuration for absolute SPEI prediction.

Configure DATA_* constants when moving to a different data host.
Checkpoint and result paths use the absolute-prediction namespace.
"""
from __future__ import annotations
from os import environ as _spei_environ
from os.path import join as _spei_join

from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent

# -----------------------------------------------------------------------------
# Data paths follow the original pre-standardized-data workflow.
# -----------------------------------------------------------------------------
DATA_CMIP6_PRETRAIN = Path(
    _spei_join(_spei_environ.get("SPEI_DATA_ROOT", "data"), 'cmip6_pretrain_new_detrend_20261015')
)
DATA_CMIP6_HISTORICAL = Path(
    _spei_join(_spei_environ.get("SPEI_DATA_ROOT", "data"), 'cmip6_processed_new_detrend_20261015')
)
DATA_CMIP6_SSP = Path(
    _spei_join(_spei_environ.get("SPEI_DATA_ROOT", "data"), 'cmip6_data_processed_new_ssp_detrend_20261015')
)
DATA_ERA5 = Path(
    _spei_join(_spei_environ.get("SPEI_DATA_ROOT", "data"), 'era5_processed_npz_new_detrend_20261015')
)

LAND_MASK_PATH = PROJECT_ROOT / "era5_processed_dataset" / "land_sea_mask.npz"

# -----------------------------------------------------------------------------
# Independent output paths.
# -----------------------------------------------------------------------------
CKPT_PRETRAIN_ROOT = (
    PROJECT_ROOT / "checkpoints-absolute-cmip6-pretrain-detrend" / "CMIP6_Pretrain"
)
CKPT_ERA5_ROOT = (
    PROJECT_ROOT / "checkpoints-absolute-era5-finetune-detrend" / "ERA5_Finetune"
)
CKPT_CMIP6_HIST_ROOT = (
    PROJECT_ROOT
    / "checkpoints-absolute-cmip6-historical-finetune-detrend"
    / "CMIP6_Finetune-12-12"
)
CKPT_CMIP6_SSP_ROOT = (
    PROJECT_ROOT
    / "checkpoints-absolute-cmip6-ssp-finetune-detrend"
    / "CMIP6_SSP_Finetune-12-12"
)

RESULT_ERA5_ROOT = (
    PROJECT_ROOT / "results-absolute-era5-finetune-detrend" / "ERA5_Finetune"
)
RESULT_CMIP6_HIST_ROOT = (
    PROJECT_ROOT
    / "results-absolute-cmip6-historical-finetune-detrend"
    / "CMIP6_Finetune-12-12"
)
RESULT_CMIP6_SSP_ROOT = PROJECT_ROOT / "results-absolute-cmip6-ssp-finetune-detrend"


MODEL_NAMES = ("ConvLSTM", "PredRNN", "SimVP", "SwinLSTM", "SwinST_7var315")
BATCH_SIZE = {
    "ConvLSTM": 4,
    "PredRNN": 2,
    "SimVP": 4,
    "SwinLSTM": 2,
    "SwinST_7var315": 2,
}
SSP_SCENARIOS = ("ssp126", "ssp370", "ssp585")

INPUT_STEP = 12
PREDICT_STEP = 12
INPUT_CHANNELS = 5
LATITUDE = 90
LONGITUDE = 180
RANDOM_SEED = 3407

# Use the same initial learning rate for the three fine-tuning tasks.
PRETRAIN_LR = 5e-5
FINETUNE_LR = 1e-5
PRETRAIN_MIN_LR = 5e-6
FINETUNE_MIN_LR = 1e-7
WEIGHT_DECAY = 3e-6
FFT_LOSS_WEIGHT = 0.1
EARLY_STOPPING_PATIENCE = 10


def configure_common_args(args):
    """Set shared tensor dimensions and the absolute-prediction flag for all five models."""
    args.input_step = INPUT_STEP
    args.predict_step = PREDICT_STEP
    args.in_shape = (INPUT_STEP, INPUT_CHANNELS, LATITUDE, LONGITUDE)
    args.out_shape = (PREDICT_STEP, 1, LATITUDE, LONGITUDE)
    args.surface_channels = INPUT_CHANNELS
    args.surface_lat = LATITUDE
    args.surface_lon = LONGITUDE
    args.land_sea_mask_path = str(LAND_MASK_PATH)
    args.train_AR_mode = False
    args.prediction_mode = "absolute"
    args.weight_decay = WEIGHT_DECAY
    args.fft_loss_weight = FFT_LOSS_WEIGHT

    # Output clipping is disabled by default. Set to 3.0 only if required by the source SPEI definition.
    args.spei_output_clip = None
    return args


def pretrain_checkpoint(model_name: str) -> Path:
    return (
        CKPT_PRETRAIN_ROOT
        / f"{model_name}_12-12"
        / model_name
        / f"{model_name}_pretrain_best.ckpt"
    )

