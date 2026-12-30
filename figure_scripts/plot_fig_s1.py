# -*- coding: utf-8 -*-
"""Plot ERA5 grid-cell NSE for five fine-tuned deep learning models.

Rows show ConvLSTM, PredRNN, SimVP, SwinLSTM and SwinST.
Columns show 1-, 3- and 6-month leads, giving fifteen panels.
Run this script directly or from an IDE.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np



warnings.filterwarnings("ignore", category=RuntimeWarning)


# =============================================================================
# Configuration.
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# Accept both ERA5 result-directory layouts:
#   results-root/ERA5_Finetune/model-name/era5_predictions.npz
#   results-root/model-name/era5_predictions.npz
RESULT_ROOT = PROJECT_ROOT / "results-absolute-era5-finetune-detrend_rebuild"
MASK_PATH = PROJECT_ROOT / "era5_processed_dataset" / "land_sea_mask.npz"
OUTPUT_DIR = SCRIPT_DIR / "figures_absolute_prediction"

DL_MODELS = (
    "ConvLSTM",
    "PredRNN",
    "SimVP",
    "SwinLSTM",
    "SwinST_7var315",
)
DISPLAY_NAMES = {
    "ConvLSTM": "ConvLSTM",
    "PredRNN": "PredRNN",
    "SimVP": "SimVP",
    "SwinLSTM": "SwinLSTM",
    "SwinST_7var315": "SwinST",
}
LEADS = (1, 3, 6)
SAVE_DPI = 500

# Latitude defaults to north-to-south ordering, as in the other plotting scripts.
# Set this option to True if the input latitude order is reversed.
FLIP_LATITUDE = False


# =============================================================================
# Data and statistics utilities.
# =============================================================================
def load_land_mask(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Land mask not found: {path}")
    with np.load(path) as data:
        key = "data" if "data" in data.files else data.files[0]
        mask = np.asarray(data[key]).squeeze()
    if mask.shape == (180, 90):
        mask = mask.T
    if mask.shape != (90, 180):
        raise ValueError(f"Land mask must have shape (90, 180), found {mask.shape}.")
    return mask == 1


def resolve_prediction_file(model_name: str) -> Path:
    candidates = (
        RESULT_ROOT / "ERA5_Finetune" / model_name / "era5_predictions.npz",
        RESULT_ROOT / model_name / "era5_predictions.npz",
    )
    for path in candidates:
        if path.is_file():
            return path
    attempted = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"ERA5 predictions for {model_name} were not found. Checked:\n{attempted}"
    )


def extract_lead_field(array: np.ndarray, lead_index: int) -> np.ndarray:
    """Extract SPEI at one lead from a four- or five-dimensional NPZ array."""
    if array.ndim == 5:
        if array.shape[2] < 1:
            raise ValueError(f"Array has no available channel: {array.shape}")
        field = np.asarray(array[:, lead_index, 0, :, :], dtype=np.float64)
    elif array.ndim == 4:
        field = np.asarray(array[:, lead_index, :, :], dtype=np.float64)
    else:
        raise ValueError(
            "Prediction arrays must be 5D [sample, lead, channel, lat, lon] or"
            f"4D [sample, lead, lat, lon], found {array.shape}."
        )
    if lead_index >= array.shape[1]:
        raise IndexError(
            f"Requested lead {lead_index + 1}, but the array contains {array.shape[1]} leads."
        )
    if field.shape[-2:] == (180, 90):
        field = np.swapaxes(field, -2, -1)
    if field.shape[-2:] != (90, 180):
        raise ValueError(f"Spatial shape must be (90, 180), found {field.shape[-2:]}.")
    return field


def calculate_grid_nse(targets: np.ndarray, preds: np.ndarray) -> np.ndarray:
    """Compute grid-cell NSE along the test-sample axis."""
    valid = np.isfinite(targets) & np.isfinite(preds)
    count = np.sum(valid, axis=0)
    obs = np.where(valid, targets, np.nan)
    sim = np.where(valid, preds, np.nan)
    obs_mean = np.nanmean(obs, axis=0, keepdims=True)
    numerator = np.nansum((obs - sim) ** 2, axis=0)
    denominator = np.nansum((obs - obs_mean) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        nse = 1.0 - numerator / denominator
    nse[(count < 2) | (denominator <= 1e-12)] = np.nan
    return nse


def load_model_nse(model_name: str, leads: Iterable[int]) -> dict[int, np.ndarray]:
    npz_path = resolve_prediction_file(model_name)
    print(f"Reading {model_name}: {npz_path}")
    with np.load(npz_path) as data:
        missing = {"preds", "targets"} - set(data.files)
        if missing:
            raise KeyError(f"{npz_path} is missing fields: {sorted(missing)}")
        preds = np.asarray(data["preds"])
        targets = np.asarray(data["targets"])
    if preds.shape != targets.shape:
        print(
            "Note: full preds and targets shapes differ."
            f"preds={preds.shape}, targets={targets.shape}；"
            "Extract their SPEI channels before comparing shapes."
        )

    result: dict[int, np.ndarray] = {}
    for lead in leads:
        pred_field = extract_lead_field(preds, lead - 1)
        target_field = extract_lead_field(targets, lead - 1)
        if pred_field.shape != target_field.shape:
            raise ValueError(
                f"SPEI shapes still differ after extraction in {npz_path}:"
                f"pred={pred_field.shape}, target={target_field.shape}。"
                "Check sample counts and spatial grids before comparing predictions and targets."
            )
        result[lead] = calculate_grid_nse(target_field, pred_field)
    return result


def area_weighted_mean(field: np.ndarray, land_mask: np.ndarray) -> float:
    lat_centers = np.linspace(89.0, -89.0, field.shape[0])
    weights = np.cos(np.deg2rad(lat_centers))[:, None]
    valid = np.isfinite(field) & land_mask
    if not np.any(valid):
        return float("nan")
    numerator = np.sum(np.where(valid, field * weights, 0.0))
    denominator = np.sum(np.where(valid, weights, 0.0))
    return float(numerator / denominator)


# =============================================================================
# Plotting functions.
# =============================================================================
def create_nse_colormap():
    # Use the same palette as plot_fig1.py:
    # light grey/white from -0.5 to 0, then pale yellow to dark red from 0 to 1.
    boundaries = np.linspace(-0.5, 1.0, 16)
    colors = [
        "#d9d9d9", "#e3e3e3", "#ededed", "#f5f5f5", "#ffffff",
        "#fff4b8", "#fee08b", "#fdbb6c", "#fc8d59", "#ef6548",
        "#e34a33", "#d73027", "#bd0026", "#a50f15", "#800026",
    ]
    cmap = mcolors.ListedColormap(colors, name="nse_skill")
    cmap.set_under("#cfcfcf")
    cmap.set_over("#67000d")
    norm = mcolors.BoundaryNorm(boundaries, cmap.N)
    return boundaries, cmap, norm


def setup_map_axis(ax):
    ax.set_global()
    projection = ccrs.Robinson()
    y_min = projection.transform_point(0, -60, ccrs.PlateCarree())[1]
    y_max = projection.transform_point(0, 90, ccrs.PlateCarree())[1]
    ax.set_ylim(y_min, y_max)
    ax.add_feature(
        cfeature.OCEAN.with_scale("110m"),
        facecolor="white", edgecolor="none", zorder=3,
    )
    ax.add_feature(
        cfeature.LAKES.with_scale("110m"),
        facecolor="white", edgecolor="#333333", linewidth=0.2, zorder=3.1,
    )
    ax.add_feature(
        cfeature.COASTLINE.with_scale("110m"),
        edgecolor="#202020", linewidth=0.38, zorder=4,
    )
    ax.spines["geo"].set_edgecolor("#333333")
    ax.spines["geo"].set_linewidth(0.65)


def plot_combined_leads(
    all_nse: dict[str, dict[int, np.ndarray]],
    land_mask: np.ndarray,
):
    """Arrange model rows and forecast-lead columns with a shared NSE colour bar."""
    boundaries, cmap, norm = create_nse_colormap()
    lon_edges = np.linspace(-180.0, 180.0, 181)
    lat_edges = np.linspace(90.0, -90.0, 91)

    fig = plt.figure(figsize=(21.25, 18.75), facecolor="white")
    grid = fig.add_gridspec(
        len(DL_MODELS), len(LEADS),
        left=0.075, right=0.985, top=0.925, bottom=0.09,
        wspace=0.035, hspace=0.13,
    )

    mesh = None
    for row, model_name in enumerate(DL_MODELS):
        for column, lead in enumerate(LEADS):
            ax = fig.add_subplot(grid[row, column], projection=ccrs.Robinson())
            setup_map_axis(ax)

            field = all_nse[model_name][lead].copy()
            if FLIP_LATITUDE:
                field = np.flipud(field)
            field = np.where(land_mask, field, np.nan)

            mesh = ax.pcolormesh(
                lon_edges, lat_edges, np.ma.masked_invalid(field),
                transform=ccrs.PlateCarree(), cmap=cmap, norm=norm,
                shading="flat", rasterized=True, zorder=1,
            )

            panel_index = row * len(LEADS) + column
            ax.text(
                0.01, 1.015, chr(ord("a") + panel_index),
                transform=ax.transAxes, ha="left", va="bottom",
                fontsize=13.5, fontweight="bold",
            )
            if row == 0:
                ax.set_title(f"{lead}-Month lead", fontsize=13.5,
                             fontweight="bold", pad=11)
            if column == 0:
                ax.text(
                    -0.09, 0.5, DISPLAY_NAMES.get(model_name, model_name),
                    transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=13.5,
                    fontweight="bold", clip_on=False,
                )

            mean_nse = area_weighted_mean(field, land_mask)
            # Correct displayed -0.00 without changing the calculated value.
            mean_nse_text = f"{mean_nse:.2f}"
            if mean_nse_text == "-0.00":
                mean_nse_text = "0.00"
            ax.text(
                0.84, 0.035, f"NSE = {mean_nse_text}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9.5, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.2),
                zorder=5,
            )

    colorbar_ax = fig.add_axes([0.25, 0.045, 0.50, 0.018])
    colorbar = fig.colorbar(
        mesh, cax=colorbar_ax, orientation="horizontal", extend="both",
        boundaries=boundaries,
    )
    colorbar.set_ticks([-0.5, 0.0, 0.5, 1.0])
    colorbar.ax.tick_params(labelsize=10)
    colorbar.set_label("Nash–Sutcliffe efficiency (NSE)", fontsize=11, labelpad=5)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / "Absolute_ERA5_5DL_Models_NSE_Lead_1_3_6_5x3_zero_display.png"
    fig.savefig(output_file, dpi=SAVE_DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {output_file}")


def main():
    print(f"Project root: {PROJECT_ROOT}")
    print(f"ERA5 result directory: {RESULT_ROOT}")
    land_mask = load_land_mask(MASK_PATH)

    all_nse: dict[str, dict[int, np.ndarray]] = {}
    for model_name in DL_MODELS:
        all_nse[model_name] = load_model_nse(model_name, LEADS)

    plot_combined_leads(all_nse, land_mask)


if __name__ == "__main__":
    # Avoid duplicate MKL/OpenMP loading errors in some Windows environments.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()

