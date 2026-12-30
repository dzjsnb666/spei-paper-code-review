"""Configuration for the ERA5 rebuild experiment. Output paths use the _rebuild suffix."""
from os import environ as _spei_environ
from os.path import join as _spei_join
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ID = 'era5_absolute_1940_2014_rebuild'
# Set SPEI_DATA_ROOT to the input directory on the compute host.
DATA_ROOT = Path(_spei_join(_spei_environ.get("SPEI_DATA_ROOT", "data")))
SOURCE_ERA5 = DATA_ROOT / 'era5'
DATA_DIR = DATA_ROOT / 'era5_processed_npz_new_detrend_20261015_rebuild'
# Checkpoints and outputs resolve relative to the project root.
# Reuse existing CMIP6 pretraining and write ERA5 rebuild outputs separately.
PRETRAIN_ROOT = PROJECT_ROOT / 'checkpoints-absolute-cmip6-pretrain-detrend' / 'CMIP6_Pretrain'
CHECKPOINT_ROOT = PROJECT_ROOT / 'checkpoints-absolute-era5-finetune-detrend_rebuild' / 'ERA5_Finetune'
RESULT_ROOT = PROJECT_ROOT / 'results-absolute-era5-finetune-detrend_rebuild' / 'ERA5_Finetune'

# The source starts in January 1940. Select 1940-2014 by consecutive month indices.
SOURCE_START = '1940-01'
DECLARED_SOURCE_END = '2024-12'
SELECT_END = '2014-12'
CUT_FRONT_MONTHS = 2
SPLIT_RANGES = {
    'train': ('1940-03', '1969-12'),
    'valid': ('1970-01', '1984-12'),
    'test': ('1985-01', '2014-12'),
}
EXPECTED_MONTHS = {'train': 358, 'valid': 180, 'test': 360}
CHANNELS = ('SPEI', 'SM', 'SST', 'Snow', 'Sea_ice')
SOURCE_FILES = (
    ('spei3_detrend.mat', 'spei3'),
    ('sm_norm.mat', 'data'),
    ('sst_norm.mat', 'data'),
    ('snow_norm.mat', 'data'),
    ('si_norm.mat', 'data'),
)
MODEL_NAMES = ('ConvLSTM', 'PredRNN', 'SimVP', 'SwinLSTM', 'SwinST_7var315')
BATCH_SIZE = {'ConvLSTM': 4, 'PredRNN': 2, 'SimVP': 4, 'SwinLSTM': 2, 'SwinST_7var315': 2}
INPUT_STEP = PREDICT_STEP = 12
RANDOM_SEED = 3407
NUM_EPOCHS = 30
FINETUNE_LR = 1e-5
MIN_LR = 1e-7
WEIGHT_DECAY = 3e-6
FFT_LOSS_WEIGHT = .1
WARMUP_EPOCHS = 1
PATIENCE = 10
NUM_WORKERS = 0

def pretrain_checkpoint(model):
    return PRETRAIN_ROOT / f'{model}_12-12' / model / f'{model}_pretrain_best.ckpt'

def new_checkpoint(model):
    return CHECKPOINT_ROOT / model / f'{model}_era5_ft_best.ckpt'
