# -*- coding: utf-8 -*-
"""Shared data loading, sample construction and modelling for the RF attribution plots.
Reference implementation under review. See rf_review_pending/README.md.
The adopted manuscript describes a 30% holdout and 100 reshuffles.
This reference uses a 20% holdout, explained variance and five permutation
repeats. Its ranking function does not implement the stated significance test.
"""
from __future__ import annotations
from os import environ as _spei_environ
from os.path import join as _spei_join
from os.path import abspath as _spei_abspath, dirname as _spei_dirname

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import regionmask
import scipy.io as sio
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import explained_variance_score
from sklearn.model_selection import train_test_split


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_ROOT = Path(_spei_join(_spei_environ.get("SPEI_DATA_ROOT", "data"), 'cmip6'))
HISTORICAL_RESULT_ROOT = Path(
    _spei_join(_spei_dirname(_spei_dirname(_spei_abspath(__file__))), 'results-absolute-cmip6-historical-finetune-detrend', 'CMIP6_Finetune-12-12', 'SimVP')
)
FUTURE_RESULT_ROOT = Path(
    _spei_join(_spei_dirname(_spei_dirname(_spei_abspath(__file__))), 'results-absolute-cmip6-ssp-finetune-detrend', 'SimVP')
)
LAND_MASK_PATH = PROJECT_ROOT / "era5_processed_dataset" / "land_sea_mask.npz"
OUTPUT_DIR = SCRIPT_DIR / "figures_absolute_prediction" / "random_forest_attribution"
CACHE_DIR = SCRIPT_DIR / ".rf_attribution_cache"

CMIP6_MODELS = (
    "ACCESS-CM2", "ACCESS-ESM1-5", "CMCC-CM2-SR5", "CMCC-ESM2",
    "EC-Earth3-Veg-LR", "GFDL-ESM4", "IPSL-CM6A-LR", "MIROC6",
    "MPI-ESM1-2-LR", "MRI-ESM2-0",
)
PERIODS = (
    ("historical", "Historical", "his"),
    ("ssp126", "SSP126", "ssp126"),
    ("ssp370", "SSP370", "ssp370"),
    ("ssp585", "SSP585", "ssp585"),
)
LEADS = (1, 3, 6)
FACTOR_NAMES = (
    "cor(Nino 3.4, SPEI)", "cor(PDO, SPEI)", "cor(IOD, SPEI)",
    "cor(Snow, SPEI)", "cor(Sea ice, SPEI)",
    "cor(SM, VPD)sigma(VPD)", "cor(SM, PET)sigma(PET)",
    "SPEI persistence", "SM memory", "Aridity", "Mean VPD",
    "VPD variance", "SPEI variance",
)

RANDOM_STATE = 20261103
TEST_SIZE = 0.20
LOWER_QUANTILE = 0.01
UPPER_QUANTILE = 0.99
N_ESTIMATORS = 200
MIN_SAMPLES_LEAF = 5
MAX_FEATURES = "sqrt"
MIN_REGION_SAMPLES = 80
MIN_VALID_FACTORS_PER_SAMPLE = 10


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_land_mask() -> np.ndarray:
    with np.load(LAND_MASK_PATH) as archive:
        key = "data" if "data" in archive.files else archive.files[0]
        mask = np.asarray(archive[key]).squeeze()
    if mask.shape == (180, 90):
        mask = mask.T
    if mask.shape != (90, 180):
        raise ValueError(f"Land mask must have shape (90,180), found {mask.shape}.")
    return mask == 1


def prediction_path(model: str, period_key: str) -> Path:
    if period_key == "historical":
        return HISTORICAL_RESULT_ROOT / f"{model}_-12-12" / f"{model}_predictions.npz"
    return FUTURE_RESULT_ROOT / model / f"{model}_{period_key}_predictions.npz"


def factor_path(model: str, factor_suffix: str) -> Path:
    return DATA_ROOT / model / f"attribution_factors_{factor_suffix}.mat"


def extract_spei(array: np.ndarray, lead_index: int) -> np.ndarray:
    if array.ndim == 5:
        field = np.asarray(array[:, lead_index, 0])
    elif array.ndim == 4:
        field = np.asarray(array[:, lead_index])
    else:
        raise ValueError(f"Invalid prediction-array dimensions: {array.shape}")
    if field.shape[-2:] == (180, 90):
        field = np.swapaxes(field, -2, -1)
    if field.shape[-2:] != (90, 180):
        raise ValueError(f"Invalid prediction spatial shape: {field.shape}")
    return field.astype(np.float32)


def grid_nse(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    length = min(pred.shape[0], target.shape[0])
    pred, target = pred[:length], target[:length]
    valid = np.isfinite(pred) & np.isfinite(target)
    count = valid.sum(axis=0)
    target_mean = np.nanmean(np.where(valid, target, np.nan), axis=0, keepdims=True)
    numerator = np.sum(np.where(valid, (target - pred) ** 2, 0.0), axis=0)
    denominator = np.sum(np.where(valid, (target - target_mean) ** 2, 0.0), axis=0)
    output = np.full(target.shape[1:], np.nan, dtype=np.float32)
    usable = (count >= 3) & (denominator > 1e-12)
    output[usable] = 1.0 - numerator[usable] / denominator[usable]
    return output


def load_nse(model: str, period_key: str, lead: int) -> np.ndarray:
    path = prediction_path(model, period_key)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as archive:
        pred = extract_spei(np.asarray(archive["preds"]), lead - 1)
        target = extract_spei(np.asarray(archive["targets"]), lead - 1)

    # Prediction NPZ arrays already have the correct orientation. Preserve latitude and longitude ordering.
    return grid_nse(pred, target)


def load_factors(model: str, suffix: str, lead: int, land_mask: np.ndarray) -> np.ndarray:
    path = factor_path(model, suffix)
    if not path.is_file():
        raise FileNotFoundError(path)
    array = np.asarray(sio.loadmat(path)["data_all"], dtype=np.float32)
    if array.shape != (180, 90, 12, 13):
        raise ValueError(f"Invalid shape for {path}: {array.shape}")
    factors = np.transpose(array[:, :, lead - 1, :], (1, 0, 2))
    # Climate-factor arrays are reversed in latitude relative to the project grid. Apply a fixed latitude flip.
    # Preserve longitude and use the fixed latitude orientation during plotting.
    factors = np.flip(factors, axis=0)
    return factors


def build_model_samples(
    model: str, period_key: str, factor_suffix: str, lead: int,
    land_mask: np.ndarray, region_mask: np.ndarray | None = None,
    region_number: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    factors = load_factors(model, factor_suffix, lead, land_mask)
    nse = load_nse(model, period_key, lead)
    finite_factor_count = np.isfinite(factors).sum(axis=-1)
    valid = (
        land_mask & np.isfinite(nse)
        & (finite_factor_count >= MIN_VALID_FACTORS_PER_SAMPLE)
    )
    if region_mask is not None and region_number is not None:
        valid &= region_mask == region_number
    return factors[valid].astype(np.float32), nse[valid].astype(np.float32)


def build_pooled_region_samples(
    period_key: str, factor_suffix: str, lead: int, region_mask: np.ndarray,
    region_number: int, land_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for model in CMIP6_MODELS:
        x, y = build_model_samples(
            model, period_key, factor_suffix, lead, land_mask,
            region_mask, region_number,
        )
        if y.size:
            xs.append(x)
            ys.append(y)
    if not xs:
        return np.empty((0, 13), np.float32), np.empty(0, np.float32)
    return np.concatenate(xs), np.concatenate(ys)


def giorgi_region_mask() -> tuple[np.ndarray, list[int], list[str]]:
    lons = np.linspace(-179.0, 179.0, 180)
    lats = np.linspace(89.0, -89.0, 90)
    regions = regionmask.defined_regions.giorgi
    mask = np.asarray(regions.mask(lons, lats))
    return mask, list(regions.numbers), list(regions.abbrevs)


@dataclass
class FittedRF:
    model: RandomForestRegressor
    x_median: np.ndarray
    x_low: np.ndarray
    x_high: np.ndarray
    y_low: float
    y_high: float
    x_test: np.ndarray
    y_test: np.ndarray
    weight_test: np.ndarray
    score: float

    def transform_x(self, x: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(x), x, self.x_median)
        return np.clip(filled, self.x_low, self.x_high)

    def clip_x_preserve_nan(self, x: np.ndarray) -> np.ndarray:
        """Clip finite values while retaining NaN for pairwise factor correlations."""
        return np.where(np.isfinite(x), np.clip(x, self.x_low, self.x_high), np.nan)


def fit_random_forest(
    x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None,
) -> FittedRF | None:
    if y.size < MIN_REGION_SAMPLES:
        return None
    if sample_weight is None:
        sample_weight = np.ones(y.shape, dtype=np.float32)
    x_train, x_test, y_train, y_test, weight_train, weight_test = train_test_split(
        x, y, sample_weight, test_size=TEST_SIZE, random_state=RANDOM_STATE,
    )
    # Estimate all imputation statistics from training data.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        x_median = np.nanmedian(x_train, axis=0)
    all_missing = ~np.isfinite(x_median)
    if np.any(all_missing):
        x_median[all_missing] = 0.0
    x_train = np.where(np.isfinite(x_train), x_train, x_median)
    x_test = np.where(np.isfinite(x_test), x_test, x_median)
    x_low = np.quantile(x_train, LOWER_QUANTILE, axis=0)
    x_high = np.quantile(x_train, UPPER_QUANTILE, axis=0)
    x_low[all_missing] = 0.0
    x_high[all_missing] = 0.0
    y_low, y_high = np.quantile(y_train, [LOWER_QUANTILE, UPPER_QUANTILE])
    x_train = np.clip(x_train, x_low, x_high)
    x_test = np.clip(x_test, x_low, x_high)
    y_train = np.clip(y_train, y_low, y_high)
    y_test = np.clip(y_test, y_low, y_high)
    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS, max_features=MAX_FEATURES,
        min_samples_leaf=MIN_SAMPLES_LEAF, random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(x_train, y_train, sample_weight=weight_train)
    score = explained_variance_score(
        y_test, model.predict(x_test), sample_weight=weight_test,
    ) * 100.0
    return FittedRF(
        model, x_median, x_low, x_high, float(y_low), float(y_high),
        x_test, y_test, weight_test.astype(np.float32), float(score),
    )


def build_model_samples_with_latitude_weights(
    model: str, period_key: str, factor_suffix: str, lead: int,
    land_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct global land samples and return cosine-latitude area weights."""
    factors = load_factors(model, factor_suffix, lead, land_mask)
    nse = load_nse(model, period_key, lead)
    finite_factor_count = np.isfinite(factors).sum(axis=-1)
    valid = (
        land_mask & np.isfinite(nse)
        & (finite_factor_count >= MIN_VALID_FACTORS_PER_SAMPLE)
    )
    latitudes = np.linspace(89.0, -89.0, land_mask.shape[0])
    latitude_weights = np.broadcast_to(
        np.cos(np.deg2rad(latitudes))[:, None], land_mask.shape,
    )
    return (
        factors[valid].astype(np.float32),
        nse[valid].astype(np.float32),
        latitude_weights[valid].astype(np.float32),
    )


def permutation_ranking(fitted: FittedRF) -> np.ndarray:
    result = permutation_importance(
        fitted.model, fitted.x_test, fitted.y_test, n_repeats=5,
        random_state=RANDOM_STATE, n_jobs=-1,
        scoring="explained_variance",
    )
    return np.argsort(result.importances_mean)[::-1]


def safe_pearson_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    output = np.full(x.shape[1], np.nan, dtype=np.float32)
    for column in range(x.shape[1]):
        valid = np.isfinite(x[:, column]) & np.isfinite(y)
        if valid.sum() >= 3 and np.std(x[valid, column]) > 0 and np.std(y[valid]) > 0:
            output[column] = np.corrcoef(x[valid, column], y[valid])[0, 1]
    return output
