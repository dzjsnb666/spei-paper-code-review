"""Array operations shared by the absolute-SPEI IG and ablation workflow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


CHANNELS = ("SPEI", "SM", "SST", "Snow", "SeaIce")
GIORGI_21 = (
    "ALA", "GRL", "WNA", "CNA", "ENA", "CAM", "AMZ", "SSA", "NEU",
    "MED", "SAH", "WAF", "EAF", "SAF", "NAS", "CAS", "TIB", "SAS",
    "EAS", "SEA", "AUS",
)
SELECTED_CMIP6 = (
    "ACCESS-CM2", "ACCESS-ESM1-5", "CMCC-CM2-SR5", "CMCC-ESM2",
    "EC-Earth3-Veg-LR", "GFDL-ESM4", "IPSL-CM6A-LR", "MIROC6",
    "MPI-ESM1-2-LR", "MRI-ESM2-0",
)
PERIODS = ("era5", "historical", "ssp126", "ssp370", "ssp585")
IG_SAMPLING_VERSION = 2
INTERVENTIONS = (
    "SPEI_recent2", "SPEI_all12", "SM_all12", "SST_all12",
    "Snow_all12", "SeaIce_all12", "SST_Nino34", "SST_IOD",
)


def check_data(data: np.ndarray, label: str) -> np.ndarray:
    if data.ndim != 4 or data.shape[1:] != (5, 90, 180):
        raise ValueError(f"{label}: expected [T,5,90,180], got {data.shape}")
    if data.shape[0] < 24:
        raise ValueError(f"{label}: fewer than 24 months")
    data = np.where(data < -9999, np.nan, data)
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )


def monthly_climatology(train: np.ndarray, first_month: int) -> tuple[np.ndarray, np.ndarray]:
    """Training-only monthly climatology, January at index zero.

    The original NPZ conversion replaces missing locations with zero. We
    retain locations with nonzero training variance as channel support.
    """
    if not 1 <= first_month <= 12:
        raise ValueError("first_month must be 1..12")
    train = check_data(train, "train")
    clim = np.empty((12, 5, 90, 180), dtype=np.float32)
    for month in range(12):
        index = np.arange(train.shape[0])[(first_month - 1 + np.arange(train.shape[0])) % 12 == month]
        if index.size == 0:
            raise ValueError(f"training data does not contain calendar month {month + 1}")
        clim[month] = train[index].mean(axis=0, dtype=np.float64)
    support = np.std(train, axis=0, dtype=np.float64) > 1e-6
    return clim, support


def baseline_window(clim: np.ndarray, window_index: int, first_month: int = 1) -> np.ndarray:
    """Match the twelve baseline months to one twelve-month input window."""
    month_ids = (first_month - 1 + window_index + np.arange(12)) % 12
    return clim[month_ids].copy()


def sample_indices(
    n_windows: int, lead: int, count: int, seed: int,
    eligible: np.ndarray | None = None, first_month: int = 1,
) -> np.ndarray:
    """Choose a deterministic, approximately calendar-balanced set of windows."""
    if not 1 <= lead <= 12:
        raise ValueError("lead must be 1..12")
    indices = np.arange(n_windows)
    if eligible is not None:
        indices = indices[np.asarray(eligible, dtype=bool)]
    if indices.size == 0:
        return indices
    if count <= 0 or count >= indices.size:
        return indices
    rng = np.random.default_rng(seed)
    target_month = (first_month - 1 + indices + 12 + lead - 1) % 12
    pools = [rng.permutation(indices[target_month == month]).tolist() for month in range(12)]
    selected: list[int] = []
    # When count < 12, always starting at January systematically excluded
    # September-December. Randomize which months are represented in that case.
    month_order = rng.permutation(12) if count < 12 else range(12)
    while len(selected) < count:
        changed = False
        for month in month_order:
            pool = pools[month]
            if pool and len(selected) < count:
                selected.append(pool.pop())
                changed = True
        if not changed:
            break
    return np.asarray(sorted(selected), dtype=np.int32)


def lat_lon() -> tuple[np.ndarray, np.ndarray]:
    return np.linspace(89.0, -89.0, 90), np.linspace(-179.0, 179.0, 180)


def region_weights(region_number: int, region_mask: np.ndarray, land: np.ndarray) -> np.ndarray:
    if region_mask.shape != (90, 180) or land.shape != (90, 180):
        raise ValueError("region_mask and land mask must be [90,180]")
    lat, _ = lat_lon()
    weights = np.cos(np.deg2rad(lat))[:, None] * ((region_mask == region_number) & land)
    total = weights.sum()
    if total <= 0:
        raise ValueError(f"Giorgi region {region_number} has no valid land cells")
    return (weights / total).astype(np.float32)


def box_mask(name: str) -> np.ndarray:
    """Masks for two physically interpretable SST perturbations."""
    lat, lon = lat_lon()
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    if name == "SST_Nino34":
        return (yy >= -5) & (yy <= 5) & (xx >= -170) & (xx <= -120)
    if name == "SST_IOD":
        west = (yy >= -10) & (yy <= 10) & (xx >= 50) & (xx <= 70)
        east = (yy >= -10) & (yy <= 0) & (xx >= 90) & (xx <= 110)
        return west | east
    raise ValueError(f"Unknown SST box: {name}")


def intervene(
    inputs: np.ndarray, baselines: np.ndarray, name: str, support: np.ndarray,
) -> np.ndarray:
    """Replace selected input elements with training-period monthly climatology."""
    if inputs.shape != baselines.shape or inputs.ndim != 5 or inputs.shape[2:] != (5, 90, 180):
        raise ValueError("inputs/baselines must match [B,12,5,90,180]")
    if support.shape != (5, 90, 180):
        raise ValueError("support must be [5,90,180]")
    if name not in INTERVENTIONS:
        raise ValueError(f"Unknown intervention: {name}")
    changed = inputs.copy()
    if name == "SPEI_recent2":
        mask = support[0]
        changed[:, 10:12, 0] = np.where(
            mask[None, None], baselines[:, 10:12, 0], changed[:, 10:12, 0]
        )
        return changed
    channels = {"SPEI_all12": 0, "SM_all12": 1, "SST_all12": 2,
                "Snow_all12": 3, "SeaIce_all12": 4}
    channel = channels.get(name, 2)
    mask = support[channel]
    if name.startswith("SST_") and name != "SST_all12":
        mask = mask & box_mask(name)
    changed[:, :, channel] = np.where(
        mask[None, None], baselines[:, :, channel], changed[:, :, channel]
    )
    return changed


@dataclass(frozen=True)
class Skill:
    nse: float
    pearson_r: float
    n_valid: int


@dataclass(frozen=True)
class GridSkillFields:
    nse: np.ndarray
    pearson_r: np.ndarray
    valid_nse: np.ndarray
    valid_r: np.ndarray


def grid_skill_fields(prediction: np.ndarray, target: np.ndarray) -> GridSkillFields:
    """Compute temporal NSE and Pearson r once for all regions on this grid."""
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[1:] != (90, 180):
        raise ValueError("prediction and target must match [N,90,180]")
    valid = np.isfinite(prediction) & np.isfinite(target)
    n = valid.sum(axis=0)
    p = np.where(valid, prediction, 0.0).astype(np.float64)
    y = np.where(valid, target, 0.0).astype(np.float64)
    mean_p = p.sum(axis=0) / np.maximum(n, 1)
    mean_y = y.sum(axis=0) / np.maximum(n, 1)
    dp = np.where(valid, p - mean_p, 0.0)
    dy = np.where(valid, y - mean_y, 0.0)
    ss_y = np.square(dy).sum(axis=0)
    ss_p = np.square(dp).sum(axis=0)
    err = np.where(valid, p - y, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        grid_nse = 1.0 - np.square(err).sum(axis=0) / ss_y
        grid_r = (dp * dy).sum(axis=0) / np.sqrt(ss_p * ss_y)
    valid_nse = (n >= 3) & (ss_y > 1e-12) & np.isfinite(grid_nse)
    valid_r = valid_nse & (ss_p > 1e-12) & np.isfinite(grid_r)
    return GridSkillFields(grid_nse, grid_r, valid_nse, valid_r)


def weighted_region_skill(fields: GridSkillFields, weights: np.ndarray) -> Skill:
    """Cosine-latitude weighted mean over one region's valid land cells."""
    if weights.shape != (90, 180):
        raise ValueError("weights must be [90,180]")
    valid_nse = (weights > 0) & fields.valid_nse
    valid_r = (weights > 0) & fields.valid_r
    def avg(values: np.ndarray, mask: np.ndarray) -> float:
        w = weights[mask].astype(np.float64)
        return float(np.sum(values[mask] * w) / w.sum()) if w.size and w.sum() else float("nan")
    return Skill(avg(fields.nse, valid_nse), avg(fields.pearson_r, valid_r), int(valid_nse.sum()))


def weighted_grid_skill(
    prediction: np.ndarray, target: np.ndarray, weights: np.ndarray,
) -> Skill:
    """Temporal grid NSE/r, then cosine-latitude weighted regional mean."""
    return weighted_region_skill(grid_skill_fields(prediction, target), weights)

