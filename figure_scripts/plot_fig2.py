# -*- coding: utf-8 -*-
"""Absolute-prediction Figure 2 using zero-clipped Delta NSE.

Panels a-i show SSP126, SSP370 and SSP585 at lead months 1, 3 and 6.
Only SimVP predictions are used. Black stippling marks land grids where at least
80% of CMIP6 models agree on the sign of ΔNSE (increase or decrease).
The right-side auxiliary panel has been removed; the main figure is now a pure 3×3 layout.

Only the difference calculation is clipped at zero:
    Delta NSE = max(future NSE, 0) - max(historical NSE, 0)
The script writes only the main figure PNG.
"""
from __future__ import annotations

import csv
import gc
import os
import re
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# Configuration
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
HISTORICAL_RESULTS_ROOT = os.path.join(
    PROJECT_ROOT,
    "results-absolute-cmip6-historical-finetune-detrend",
    "CMIP6_Finetune-12-12",
)
FUTURE_RESULTS_ROOT = os.path.join(
    PROJECT_ROOT, "results-absolute-cmip6-ssp-finetune-detrend"
)
LAND_MASK_PATH = os.path.join(PROJECT_ROOT, "era5_processed_dataset", "land_sea_mask.npz")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "figures_absolute_prediction")
CACHE_DIR = os.path.join(SCRIPT_DIR, "_cache_absolute_prediction_nse")

SCENARIOS: Sequence[Tuple[str, str]] = (
    ("ssp126", "SSP126"),
    ("ssp370", "SSP370"),
    ("ssp585", "SSP585"),
)
TARGET_DL_MODEL = "SimVP"
LEAD_INDICES = (0, 2, 5)
LEAD_TITLES = ("1-Month lead", "3-Month lead", "6-Month lead")
PREDICT_STEPS = 12
AGREEMENT_THRESHOLD = 0.80

# With SimVP alone, each DL-by-CMIP6 member represents one climate model.
CONSENSUS_UNIT = "cmip6"

# Fixed model selection shared by Figures 1 and 2. Indices are zero-based.
EXCLUDE_SORTED_INDICES = (2,3,4,7,8,13)
EXCLUDED_CMIP6_NAMES: Sequence[str] = ()

# Use symmetric limits of -0.50 to 0.50 to avoid early saturation of positive changes.
CHANGE_LIMIT: Optional[float] = 0.35
AUTO_LIMIT_QUANTILE = 98.0

STIPPLE_STRIDE = 1
STIPPLE_SIZE = 2.0
STIPPLE_ALPHA = 0.88
# "direction": stipple where at least 80% of CMIP6 models agree on either change direction.
# "increase": stipple only where at least 80% of models show increasing NSE.
# Use direction agreement as the default stippling criterion.
STIPPLE_MODE = "direction"
SAVE_DPI = 600
RECOMPUTE_CACHE = False
MAP_OUTLINE_WIDTH = 1.2  # Keep the map outline visible when reducing the 600-dpi figure.
COASTLINE_WIDTH = 0.7

SCENARIO_COLORS = {
    "ssp126": "#2c7bb6",
    "ssp370": "#f39c34",
    "ssp585": "#d73027",
}


@dataclass(frozen=True)
class DLModelPair:
    historical_name: str
    future_name: str


@dataclass(frozen=True)
class CMIP6ModelPair:
    historical_name: str
    future_name: str


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    return cleaned.strip("._") or "unnamed"


def list_subdirectories(path: str) -> List[str]:
    if not os.path.isdir(path):
        return []
    return sorted(
        name for name in os.listdir(path)
        if os.path.isdir(os.path.join(path, name))
    )


def discover_dl_model_pairs() -> List[DLModelPair]:
    hist_map = {
        normalize_name(name): name for name in list_subdirectories(HISTORICAL_RESULTS_ROOT)
    }
    fut_map = {
        normalize_name(name): name for name in list_subdirectories(FUTURE_RESULTS_ROOT)
    }
    key = normalize_name(TARGET_DL_MODEL)
    if key not in hist_map or key not in fut_map:
        raise FileNotFoundError(
            f"Both historical and future results must contain a {TARGET_DL_MODEL} directory.\n"
            f"Historical: {HISTORICAL_RESULTS_ROOT}\nFuture: {FUTURE_RESULTS_ROOT}"
        )
    pair = DLModelPair(hist_map[key], fut_map[key])
    print(f"\nUsing deep learning model: {pair.historical_name} <-> {pair.future_name}")
    return [pair]


def discover_cmip6_model_pairs(dl_pairs: Sequence[DLModelPair]) -> List[CMIP6ModelPair]:
    hist_names: Dict[str, str] = {}
    future_names: Dict[str, Dict[str, str]] = {scenario: {} for scenario, _ in SCENARIOS}

    for dl_pair in dl_pairs:
        hist_dir = os.path.join(HISTORICAL_RESULTS_ROOT, dl_pair.historical_name)
        for dirname in list_subdirectories(hist_dir):
            if dirname.endswith("_-12-12"):
                model = dirname[:-len("_-12-12")]
                hist_names.setdefault(normalize_name(model), model)

        future_dir = os.path.join(FUTURE_RESULTS_ROOT, dl_pair.future_name)
        for model in list_subdirectories(future_dir):
            key = normalize_name(model)
            for scenario, _ in SCENARIOS:
                file_path = os.path.join(
                    future_dir, model, f"{model}_{scenario}_predictions.npz"
                )
                if os.path.exists(file_path):
                    future_names[scenario].setdefault(key, model)

    common = set(hist_names)
    for scenario, _ in SCENARIOS:
        common &= set(future_names[scenario])

    pairs = [
        CMIP6ModelPair(hist_names[key], future_names[SCENARIOS[0][0]][key])
        for key in sorted(common, key=lambda item: hist_names[item].lower())
    ]
    if len(pairs) != 16:
        raise RuntimeError(f"Expected 16 SimVP-CMIP6 models shared by all scenarios before selection, found {len(pairs)}. Check model indexing.")
    excluded_index_names = {
        pairs[index].historical_name
        for index in EXCLUDE_SORTED_INDICES if 0 <= index < len(pairs)
    }
    excluded_norms = {normalize_name(name) for name in EXCLUDED_CMIP6_NAMES}
    kept = [
        pair for pair in pairs
        if pair.historical_name not in excluded_index_names
        and normalize_name(pair.historical_name) not in excluded_norms
    ]
    print(f"\nCMIP6 models shared by all three SSP scenarios before exclusion: {len(pairs)}")
    if excluded_index_names:
        print("Excluded by the fixed historical NSE selection:", ", ".join(sorted(excluded_index_names)))
    print(f"Final CMIP6 model count for Figure 2: {len(kept)}")
    if len(kept) != 10:
        raise RuntimeError(f"Figure 2 requires 10 CMIP6 models, found {len(kept)}.")
    return kept


def historical_prediction_path(dl_name: str, cmip6_name: str) -> str:
    return os.path.join(
        HISTORICAL_RESULTS_ROOT, dl_name, f"{cmip6_name}_-12-12",
        f"{cmip6_name}_predictions.npz"
    )


def future_prediction_path(dl_name: str, cmip6_name: str, scenario: str) -> str:
    return os.path.join(
        FUTURE_RESULTS_ROOT, dl_name, cmip6_name,
        f"{cmip6_name}_{scenario}_predictions.npz"
    )


def calculate_grid_nse(targets: np.ndarray, preds: np.ndarray) -> np.ndarray:
    targets = np.asarray(targets, dtype=np.float32)
    preds = np.asarray(preds, dtype=np.float32)
    valid = np.isfinite(targets) & np.isfinite(preds)
    count = np.sum(valid, axis=0)
    obs = np.where(valid, targets, np.nan)
    sim = np.where(valid, preds, np.nan)
    obs_mean = np.nanmean(obs, axis=0, keepdims=True)
    numerator = np.nansum((obs - sim) ** 2, axis=0)
    denominator = np.nansum((obs - obs_mean) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        nse = 1.0 - numerator / denominator
    nse[(denominator <= 1e-12) | (count < 2)] = np.nan
    return nse.astype(np.float32)


def nse_cache_path(period: str, dl_name: str, cmip6_name: str,
                   scenario: Optional[str] = None) -> str:
    parts = [CACHE_DIR, period]
    if scenario:
        parts.append(scenario)
    parts.extend([safe_name(dl_name), f"{safe_name(cmip6_name)}_grid_nse.npz"])
    return os.path.join(*parts)


def load_or_calculate_nse(prediction_file: str, cache_file: str) -> np.ndarray:
    # Generate the final image only. Retain arguments for caller compatibility.
    del cache_file
    if not os.path.exists(prediction_file):
        raise FileNotFoundError(prediction_file)

    print(f"      Computing grid-cell NSE: {prediction_file}")
    with np.load(prediction_file) as data:
        if "preds" not in data or "targets" not in data:
            raise KeyError(f"NPZ file lacks preds or targets: {prediction_file}")
        preds = np.asarray(data["preds"])
        targets = np.asarray(data["targets"])
    if preds.ndim != 5 or targets.ndim != 5:
        raise ValueError(
            f"Arrays must have shape [sample, lead, channel, lat, lon],"
            f"preds={preds.shape}, targets={targets.shape}"
        )
    steps = min(PREDICT_STEPS, preds.shape[1], targets.shape[1])
    nse = np.empty((steps, preds.shape[-2], preds.shape[-1]), dtype=np.float32)
    for lead in range(steps):
        nse[lead] = calculate_grid_nse(
            targets[:, lead, 0, :, :], preds[:, lead, 0, :, :]
        )
    del preds, targets
    gc.collect()
    return nse


def nanmean_stack(arrays: Sequence[np.ndarray]) -> np.ndarray:
    if not arrays:
        raise ValueError("Cannot average an empty array list")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack(arrays, axis=0), axis=0).astype(np.float32)


def find_actual_future_cmip_name(future_dl_name: str, wanted_name: str) -> Optional[str]:
    target = normalize_name(wanted_name)
    root = os.path.join(FUTURE_RESULTS_ROOT, future_dl_name)
    for dirname in list_subdirectories(root):
        if normalize_name(dirname) == target:
            return dirname
    return None


def process_scenario(scenario: str, dl_pairs: Sequence[DLModelPair],
                     cmip6_pairs: Sequence[CMIP6ModelPair],
                     land_mask: np.ndarray) -> Dict[str, object]:
    cmip_hist: List[np.ndarray] = []
    cmip_future: List[np.ndarray] = []
    cmip_delta: List[np.ndarray] = []
    all_member_delta: List[np.ndarray] = []
    used_models: List[str] = []
    used_members = 0

    print("\n" + "=" * 78)
    print(f"⏳ Processing {scenario.upper()}")
    print("=" * 78)

    for index, cmip_pair in enumerate(cmip6_pairs, 1):
        print(f"\n  [{index:02d}/{len(cmip6_pairs):02d}] {cmip_pair.historical_name}")
        histories: List[np.ndarray] = []
        futures: List[np.ndarray] = []
        deltas: List[np.ndarray] = []

        for dl_pair in dl_pairs:
            actual_future_name = find_actual_future_cmip_name(
                dl_pair.future_name, cmip_pair.future_name
            )
            if actual_future_name is None:
                continue
            hist_file = historical_prediction_path(
                dl_pair.historical_name, cmip_pair.historical_name
            )
            fut_file = future_prediction_path(
                dl_pair.future_name, actual_future_name, scenario
            )
            if not os.path.exists(hist_file):
                raise FileNotFoundError(f"Historical predictions missing for {dl_pair.historical_name}: {hist_file}")
            if not os.path.exists(fut_file):
                raise FileNotFoundError(f"Future predictions missing for {dl_pair.future_name}: {fut_file}")

            hist_nse = load_or_calculate_nse(
                hist_file,
                nse_cache_path("historical", dl_pair.historical_name,
                               cmip_pair.historical_name),
            )
            fut_nse = load_or_calculate_nse(
                fut_file,
                nse_cache_path("future", dl_pair.future_name,
                               actual_future_name, scenario),
            )
            steps = min(PREDICT_STEPS, hist_nse.shape[0], fut_nse.shape[0])
            hist_nse = hist_nse[:steps].copy()
            fut_nse = fut_nse[:steps].copy()
            hist_nse[:, ~land_mask] = np.nan
            fut_nse[:, ~land_mask] = np.nan
            # Apply the zero threshold only when computing differences. Preserve
            # the original historical and future NSE for period-specific statistics.
            hist_for_delta = np.maximum(hist_nse, 0.0)
            fut_for_delta = np.maximum(fut_nse, 0.0)
            delta = fut_for_delta - hist_for_delta
            histories.append(hist_nse)
            futures.append(fut_nse)
            deltas.append(delta)
            all_member_delta.append(delta)
            used_members += 1

        if len(deltas) != 1:
            raise RuntimeError(f"Expected one SimVP prediction pair for {cmip_pair.historical_name}/{scenario}, found {len(deltas)}.")
        cmip_hist.append(nanmean_stack(histories))
        cmip_future.append(nanmean_stack(futures))
        cmip_delta.append(nanmean_stack(deltas))
        used_models.append(cmip_pair.historical_name)
        print(f"      Using one DL model: {dl_pairs[0].historical_name}")

    if len(used_models) != 10 or used_members != 10:
        raise RuntimeError(f"{scenario.upper()} requires 10 CMIP6 models and one SimVP model. Found models={len(used_models)}, members={used_members}.")

    hist_stack = np.stack(cmip_hist, axis=0)
    future_stack = np.stack(cmip_future, axis=0)
    delta_stack_cmip6 = np.stack(cmip_delta, axis=0)
    delta_stack_members = np.stack(all_member_delta, axis=0)

    mean_historical = np.nanmean(hist_stack, axis=0).astype(np.float32)
    mean_future = np.nanmean(future_stack, axis=0).astype(np.float32)
    mean_delta = np.nanmean(delta_stack_cmip6, axis=0).astype(np.float32)

    if CONSENSUS_UNIT.lower() == "member":
        consensus_stack = delta_stack_members
    else:
        consensus_stack = delta_stack_cmip6

    valid_consensus = np.isfinite(consensus_stack)
    valid_member_count = np.sum(valid_consensus, axis=0)
    positive_member_count = np.sum(valid_consensus & (consensus_stack > 0), axis=0)
    negative_member_count = np.sum(valid_consensus & (consensus_stack < 0), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Retain increase agreement for robust_increase_pct statistics.
        agreement_fraction = (positive_member_count / valid_member_count).astype(np.float32)
        # Direction agreement includes either increases or decreases with at least 80% agreement.
        # The stippling criterion measures multimodel agreement.
        direction_agreement_fraction = (
            np.maximum(positive_member_count, negative_member_count) / valid_member_count
        ).astype(np.float32)
    agreement_fraction[valid_member_count == 0] = np.nan
    direction_agreement_fraction[valid_member_count == 0] = np.nan

    return {
        "scenario": scenario,
        "mean_historical": mean_historical,
        "mean_future": mean_future,
        "mean_delta": mean_delta,
        "agreement_fraction": agreement_fraction,
        "direction_agreement_fraction": direction_agreement_fraction,
        "n_cmip6": len(used_models),
        "n_members": used_members,
        "cmip6_models": used_models,
    }


def latitude_weights(nlat: int, nlon: int) -> np.ndarray:
    lats = np.linspace(89.0, -89.0, nlat)
    return np.broadcast_to(np.cos(np.deg2rad(lats))[:, None], (nlat, nlon)).copy()


def weighted_fraction(condition: np.ndarray, valid: np.ndarray, weights: np.ndarray) -> float:
    mask = valid & np.isfinite(weights)
    denominator = np.sum(weights[mask])
    if denominator <= 0:
        return np.nan
    return float(100.0 * np.sum(weights[mask & condition]) / denominator)


def weighted_mean(values: np.ndarray, valid: np.ndarray, weights: np.ndarray) -> float:
    mask = valid & np.isfinite(values) & np.isfinite(weights)
    denominator = np.sum(weights[mask])
    if denominator <= 0:
        return np.nan
    return float(np.sum(values[mask] * weights[mask]) / denominator)


def calculate_area_statistics(result: Dict[str, object], land_mask: np.ndarray) -> Dict[str, np.ndarray]:
    delta = np.asarray(result["mean_delta"])
    historical = np.asarray(result["mean_historical"])
    future = np.asarray(result["mean_future"])
    agreement = np.asarray(result["agreement_fraction"])
    weights = latitude_weights(delta.shape[-2], delta.shape[-1])

    stats = {key: [] for key in (
        "increase_pct", "decrease_pct", "robust_increase_pct",
        "historical_mean_nse", "future_mean_nse", "delta_mean_nse"
    )}
    for lead in range(delta.shape[0]):
        valid = land_mask & np.isfinite(delta[lead])
        stats["increase_pct"].append(weighted_fraction(delta[lead] > 0, valid, weights))
        stats["decrease_pct"].append(weighted_fraction(delta[lead] < 0, valid, weights))
        stats["robust_increase_pct"].append(
            weighted_fraction(agreement[lead] >= AGREEMENT_THRESHOLD, valid, weights)
        )
        stats["historical_mean_nse"].append(weighted_mean(historical[lead], valid, weights))
        stats["future_mean_nse"].append(weighted_mean(future[lead], valid, weights))
        stats["delta_mean_nse"].append(weighted_mean(delta[lead], valid, weights))
    return {key: np.asarray(value, dtype=float) for key, value in stats.items()}


def determine_change_limit(results: Dict[str, Dict[str, object]]) -> float:
    if CHANGE_LIMIT is not None:
        return float(CHANGE_LIMIT)
    values = []
    for scenario, _ in SCENARIOS:
        delta = np.asarray(results[scenario]["mean_delta"])
        for lead in LEAD_INDICES:
            values.append(np.abs(delta[lead][np.isfinite(delta[lead])]))
    merged = np.concatenate([v for v in values if v.size])
    q = float(np.nanpercentile(merged, AUTO_LIMIT_QUANTILE))
    limit = max(0.05, np.ceil(q / 0.05) * 0.05)
    return min(limit, 1.0)


def make_change_colormap(levels):
    # Use red for negative changes, blue for positive changes and a warm near-white at zero
    # to distinguish zero change from the white ocean background.
    colors = [
        "#67001f", "#8e001f", "#b2182b", "#d73027", "#f46d43",
        "#fdae61", "#f7f6f2",
        "#d9eaf2", "#abd9e9", "#74add1", "#4575b4", "#313695", "#1f2d6b",
    ]
    continuous = mcolors.LinearSegmentedColormap.from_list(
        "delta_nse_offwhite_center", colors, N=256
    )
    # Use one colour between each pair of boundaries, as in Figure 1.
    # Sample interval midpoints to retain the red-to-white-to-blue palette.
    centers = 0.5 * (levels[:-1] + levels[1:])
    fractions = (centers - levels[0]) / (levels[-1] - levels[0])
    cmap = mcolors.ListedColormap(
        continuous(fractions), name="delta_nse_discrete"
    )
    cmap.set_under("#4d0015")
    cmap.set_over("#17245a")
    return cmap


def draw_map_panel(fig, gs_loc, result, stats, lead_idx, title, letter, row_label,
                   cmap, norm, levels, land_mask):
    ax = fig.add_subplot(gs_loc, projection=ccrs.Robinson())
    ax.set_global()
    proj = ccrs.Robinson()
    ax.set_ylim(
        proj.transform_point(0, -60, ccrs.PlateCarree())[1],
        proj.transform_point(0, 90, ccrs.PlateCarree())[1],
    )

    delta = np.asarray(result["mean_delta"])[lead_idx]

    # Plot using the actual 2-degree cell boundaries to avoid coastal interpolation
    # outside land areas. Latitude is ordered north to south.
    nlat, nlon = delta.shape
    lon_edges = np.linspace(-180.0, 180.0, nlon + 1)
    lat_edges = np.linspace(90.0, -90.0, nlat + 1)
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])

    mesh = ax.pcolormesh(
        lon_edges, lat_edges, np.ma.masked_invalid(delta),
        cmap=cmap, norm=norm, shading="flat", rasterized=True,
        transform=ccrs.PlateCarree(), zorder=1
    )

    # Cover ocean and lake portions of coastal cells with Natural Earth polygons,
    # then draw coastlines above them.
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="white", edgecolor="none", zorder=5.2)
    ax.add_feature(cfeature.LAKES.with_scale("110m"), facecolor="white", edgecolor="black", linewidth=0.25, zorder=5.3)
    ax.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=COASTLINE_WIDTH, edgecolor="black", zorder=5.5)
    outline = ax.spines["geo"]
    outline.set_linewidth(MAP_OUTLINE_WIDTH)
    outline.set_edgecolor("black")
    outline.set_alpha(1.0)
    outline.set_zorder(20)

    # Window-specific Mann-Kendall p values are unavailable for these fields.
    # Stippling therefore denotes at least 80% agreement on change direction.
    if STIPPLE_MODE.lower() == "increase":
        agreement = np.asarray(result["agreement_fraction"])[lead_idx]
    else:
        agreement = np.asarray(result["direction_agreement_fraction"])[lead_idx]

    significant = land_mask & np.isfinite(agreement) & (agreement >= AGREEMENT_THRESHOLD)
    rr, cc = np.where(significant)
    keep = (rr % STIPPLE_STRIDE == 0) & (cc % STIPPLE_STRIDE == 0)
    ax.scatter(lon_centers[cc[keep]], lat_centers[rr[keep]], s=STIPPLE_SIZE, marker=".",
               c="black", alpha=STIPPLE_ALPHA, linewidths=0,
               transform=ccrs.PlateCarree(), zorder=5)

    ax.text(-0.01, 1.02, letter, transform=ax.transAxes, fontsize=23,
            fontweight="bold", va="bottom", clip_on=False)
    if title:
        ax.text(0.5, 1.04, title, transform=ax.transAxes, fontsize=15,
                ha="center", va="bottom", clip_on=False)
    if row_label:
        ax.text(-0.075, 0.5, row_label, transform=ax.transAxes, rotation=90,
                fontsize=18, ha="center", va="center", clip_on=False)

    histogram_valid = land_mask & np.isfinite(delta)
    valid_values = delta[histogram_valid]
    histogram_weights = latitude_weights(nlat, nlon)[histogram_valid]
    inset = ax.inset_axes([0.115, 0.14, 0.17, 0.18])
    weighted_counts, edges = np.histogram(
        np.clip(valid_values, levels[0], levels[-1]),
        bins=levels,
        weights=histogram_weights,
    )
    total_area = np.sum(histogram_weights)
    freqs = weighted_counts / total_area if total_area > 0 else np.zeros_like(weighted_counts)
    for freq, left, right in zip(freqs, edges[:-1], edges[1:]):
        center = 0.5 * (left + right)
        inset.bar(left, freq, width=right-left, align="edge",
                  color=cmap(norm(center)), edgecolor="black", linewidth=0.35)
    inset.axvline(0, color="black", linestyle="--", linewidth=0.9)
    inset.set_xlim(levels[0], levels[-1])
    inset.set_xticks([levels[0], 0, levels[-1]])
    inset.set_xticklabels([f"{levels[0]:.2f}", "0", f"{levels[-1]:.2f}"])

    # Hide the frequency-axis zero to prevent overlap with the horizontal-axis zero
    # at the lower-left corner.
    max_freq = float(np.nanmax(freqs)) if freqs.size else 0.0
    if max_freq <= 0.20:
        y_ticks = [0.0, 0.1, 0.2]
    elif max_freq <= 0.40:
        y_ticks = [0.0, 0.2, 0.4]
    else:
        y_ticks = [0.0, 0.25, 0.50]
    y_top = max(y_ticks[-1], max_freq * 1.08, 0.05)
    inset.set_ylim(0, y_top)
    inset.set_yticks(y_ticks)
    inset.set_yticklabels([""] + [f"{value:g}" for value in y_ticks[1:]])

    inset.tick_params(axis="x", labelsize=8, direction="in", pad=2)
    inset.tick_params(axis="y", labelsize=8, direction="in", pad=2)
    inset.spines["left"].set_position(("outward", 1.5))
    inset.spines["bottom"].set_position(("outward", 1.5))
    inset.spines["top"].set_visible(False)
    inset.spines["right"].set_visible(False)
    inset.patch.set_alpha(0)

    inc = stats["increase_pct"][lead_idx] / 100.0
    dec = stats["decrease_pct"][lead_idx] / 100.0
    ax.text(0.68, 0.07, f"{dec:.2f}", transform=ax.transAxes,
            color="#b2182b", fontsize=14, ha="left")
    ax.text(0.68, 0.015, f"{inc:.2f}", transform=ax.transAxes,
            color="#2166ac", fontsize=14, ha="left")
    return mesh


def save_statistics_csv(results, all_stats, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "scenario", "lead_month", "increase_area_pct", "decrease_area_pct",
            "robust_increase_area_pct", "historical_area_weighted_mean_nse",
            "future_area_weighted_mean_nse", "area_weighted_mean_delta_nse",
            "n_cmip6_models", "n_dl_cmip6_members",
        ])
        for scenario, _ in SCENARIOS:
            stats = all_stats[scenario]
            for lead in range(PREDICT_STEPS):
                writer.writerow([
                    scenario, lead + 1, stats["increase_pct"][lead],
                    stats["decrease_pct"][lead], stats["robust_increase_pct"][lead],
                    stats["historical_mean_nse"][lead], stats["future_mean_nse"][lead],
                    stats["delta_mean_nse"][lead], results[scenario]["n_cmip6"],
                    results[scenario]["n_members"],
                ])


def save_derived_npz(results, all_stats, path):
    payload = {}
    for scenario, _ in SCENARIOS:
        for key in ("mean_historical", "mean_future", "mean_delta", "agreement_fraction", "direction_agreement_fraction"):
            payload[f"{scenario}_{key}"] = results[scenario][key]
        for key, value in all_stats[scenario].items():
            payload[f"{scenario}_{key}"] = value
    np.savez_compressed(path, **payload)


def draw_supplementary_absolute_nse(all_stats, path):
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    months = np.arange(1, PREDICT_STEPS + 1)

    # The historical period is shared by all SSP scenarios. With the same CMIP6 models,
    # the three historical mean NSE fields should be identical. Draw one reference line
    # to avoid scenario-specific historical labels.
    first_scenario = SCENARIOS[0][0]
    ax.plot(months, all_stats[first_scenario]["historical_mean_nse"],
            color="black", linewidth=1.8, linestyle="--", alpha=0.8,
            label="Historical")

    for scenario, label in SCENARIOS:
        color = SCENARIO_COLORS[scenario]
        ax.plot(months, all_stats[scenario]["future_mean_nse"], color=color,
                linewidth=2.4, marker="o", markersize=4, label=f"{label} future")

    ax.set_xlabel("Lead time (month)", fontsize=13)
    ax.set_ylabel("Area-weighted mean NSE", fontsize=13)
    ax.set_xticks(months)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=False, ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)


def plot_figure2(results, all_stats, land_mask, output_path):
    limit = determine_change_limit(results)
    levels = np.linspace(-limit, limit, 17)
    cmap = make_change_colormap(levels)
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    print(f"\n🎨 Figure 2 symmetric ΔNSE color limit: ±{limit:.2f}")

    # Retain only the 3-by-3 map panels.
    fig = plt.figure(figsize=(22.5, 13.2), facecolor="white")
    gs = fig.add_gridspec(
        3, 3,
        width_ratios=[1.0, 1.0, 1.0],
        left=0.055, right=0.985, top=0.945, bottom=0.12,
        wspace=0.055, hspace=0.08,
    )

    mesh = None
    letters = iter("abcdefghi")
    for row, (scenario, row_label) in enumerate(SCENARIOS):
        for col, (lead_idx, title) in enumerate(zip(LEAD_INDICES, LEAD_TITLES)):
            mesh = draw_map_panel(
                fig, gs[row, col], results[scenario], all_stats[scenario], lead_idx,
                title if row == 0 else "", next(letters), row_label if col == 0 else "",
                cmap, norm, levels, land_mask,
            )


    cbar_ax = fig.add_axes([0.20, 0.055, 0.60, 0.018])
    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(scalar, cax=cbar_ax, orientation="horizontal", extend="both")
    cbar.set_ticks([-limit, -limit / 2, 0, limit / 2, limit])
    cbar.ax.tick_params(labelsize=12)

    fig.savefig(output_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(LAND_MASK_PATH):
        raise FileNotFoundError(f"Land mask not found: {LAND_MASK_PATH}")
    land_mask = np.load(LAND_MASK_PATH)["data"].squeeze() == 1

    dl_pairs = discover_dl_model_pairs()
    cmip6_pairs = discover_cmip6_model_pairs(dl_pairs)

    results: Dict[str, Dict[str, object]] = {}
    all_stats: Dict[str, Dict[str, np.ndarray]] = {}
    for scenario, _ in SCENARIOS:
        result = process_scenario(scenario, dl_pairs, cmip6_pairs, land_mask)
        results[scenario] = result
        all_stats[scenario] = calculate_area_statistics(result, land_mask)

    figure_path = os.path.join(
        OUTPUT_DIR, "Absolute_Fig2_Zero_Clipped_Delta_Future_Predictability_Change_3x3_only_SimVP.png"
    )
    plot_figure2(results, all_stats, land_mask, figure_path)

    print("\n" + "=" * 78)
    print("✅ Figure 2 completed")
    print(f"Main figure: {figure_path}")
    print("Ensemble definition: 10 CMIP6 models x 1 SimVP = 10 members per scenario.")
    for stale_name in (
        "Absolute_Fig2_Zero_Clipped_Delta_area_statistics.csv",
        "Absolute_Fig2_Zero_Clipped_Delta_derived_data.npz",
    ):
        stale_path = os.path.join(OUTPUT_DIR, stale_name)
        if os.path.exists(stale_path):
            print(f"Old statistics were not updated by this plot and must be regenerated: {stale_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
