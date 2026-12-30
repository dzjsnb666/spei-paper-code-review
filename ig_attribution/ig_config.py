"""Manual settings for direct execution from an IDE.

Run compute_ig.py, aggregate_ig.py and
plot_ig.py in sequence. All three use OUTPUT_DIR below.
"""
from os import environ as _spei_environ
from os.path import join as _spei_join

from pathlib import Path


# User settings.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input NPZ directories.
DATA_ERA5 = Path(_spei_join(_spei_environ.get("SPEI_DATA_ROOT", "data"), 'era5_processed_npz_new_detrend_20261015_rebuild'))
DATA_HISTORICAL = Path(_spei_join(_spei_environ.get("SPEI_DATA_ROOT", "data"), 'cmip6_processed_new_detrend_20261015'))
DATA_FUTURE = Path(_spei_join(_spei_environ.get("SPEI_DATA_ROOT", "data"), 'cmip6_data_processed_new_ssp_detrend_20261015'))
LAND_MASK = PROJECT_ROOT / "era5_processed_dataset" / "land_sea_mask.npz"

# Checkpoint roots. ERA5 uses the verified _rebuild checkpoint directory.
CKPT_ERA5_ROOT = PROJECT_ROOT / "checkpoints-absolute-era5-finetune-detrend_rebuild" / "ERA5_Finetune"
CKPT_HISTORICAL_ROOT = PROJECT_ROOT / "checkpoints-absolute-cmip6-historical-finetune-detrend" / "CMIP6_Finetune-12-12"
CKPT_FUTURE_ROOT = PROJECT_ROOT / "checkpoints-absolute-cmip6-ssp-finetune-detrend" / "CMIP6_SSP_Finetune-12-12"

# Store formal outputs separately from earlier test runs.
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs_formal"

# Available periods: era5, historical, ssp126, ssp370 and ssp585.
# The default includes ERA5, historical CMIP6 and all three future scenarios.
# Use ("era5",) to run ERA5 alone.
PERIODS_TO_RUN = ("era5", "historical", "ssp126", "ssp370", "ssp585")
CMIP6_MODELS_TO_RUN = ("all",)  # all selects the ten climate models retained for the paper. Alternatively specify names.
REGIONS_TO_RUN = ("all",)  # All twenty-one Giorgi regions. Use ("WNA","AMZ") for a subset.
LEADS_TO_RUN = (3, 6)  # Use (1,3,6) to include the first forecast month.

# IG sample count per region, lead and model, and integration steps.
IG_SAMPLES = 36  # Approximately three samples per target calendar month. Zero selects all windows.
IG_STEPS = 32    # Increase to 64 if the completeness error remains large.
IG_SAMPLE_MODE = "calendar"  # Figures use abs_map. Signed values can cancel across wet and dry months.
IG_TARGET = "drought"       # drought attributes -SPEI. spei attributes SPEI.

# Ablation analysis: zero selects all 337 test windows.
ABLATION_SAMPLES = 0
BATCH_SIZE = 2
INTERVENTIONS_TO_RUN = (
    "SPEI_recent2", "SPEI_all12", "SM_all12", "SST_all12", "Snow_all12",
    "SeaIce_all12", "SST_Nino34", "SST_IOD",
)
RANDOM_SEED = 3407

ONLY_IG = False
ONLY_ABLATION = False
SKIP_EXISTING = True
CHECK_PATHS_ONLY = False  # True lists paths without running inference.

# Aggregation and plotting settings.
REQUIRE_TEN_MODELS = True  # Set to False temporarily to aggregate fewer than ten completed models.
PLOT_DPI = 250
PLOT_OUTPUT_SUBDIR = "figures_publication"  # Keep the earlier figures directory available for comparison.
PLOT_MAP_QUANTILE = 99.0  # Normalize each variable map using this percentile.
PLOT_MAP_FLOOR = 0.03     # Show normalized intensities below 3% as white.
# End of user settings.
