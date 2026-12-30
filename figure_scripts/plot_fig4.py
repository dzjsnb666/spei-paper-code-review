# -*- coding: utf-8 -*-
"""Plot future changes in four key variables for three SSP scenarios at lead 3.

Layout: four rows by three columns.
    Rows: cor(Nino 3.4, SPEI), SPEI persistence, aridity and SPEI variance.
    Columns: SSP126, SSP370 and SSP585.

Inputs are precomputed attribution-factor ensemble means and agreement MAT files.
    change_all_mean[lon, lat, lead, variable]
    change_consis[lon, lat, lead, variable]

Dots mark at least 80% agreement. The script writes a PNG without intermediate caches.

The manuscript labels the fourth plotted field as SPEI variance. Verify the
upstream formal MAT calculation and units before release, as documented in
rf_review_pending/README.md.
"""
from __future__ import annotations
from os import environ as _spei_environ
from os.path import join as _spei_join

import math
import os
import string
import warnings
from pathlib import Path
from typing import Dict, Sequence, Tuple

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio


warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# 1. Paths and configuration.
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# Set SPEI_DATA_ROOT to the data directory on the compute host.
DATA_DIR = Path(_spei_join(_spei_environ.get("SPEI_DATA_ROOT", "data"), 'cmip6'))
LAND_MASK_PATH = PROJECT_ROOT / "era5_processed_dataset" / "land_sea_mask.npz"
OUTPUT_DIR = SCRIPT_DIR / "figures_absolute_prediction"
OUTPUT_PATH = OUTPUT_DIR / "Absolute_SimVP_Key_Variable_Changes_Lead3_4x3.png"

SCENARIOS: Sequence[Tuple[str, str]] = (
    ("ssp126", "SSP126"),
    ("ssp370", "SSP370"),
    ("ssp585", "SSP585"),
)

MEAN_VARIABLE_NAME = "change_all_mean"
CONSISTENCY_VARIABLE_NAME = "change_consis"

# MAT arrays have shape [180 longitudes, 90 latitudes, 12 leads, 13 factors].
EXPECTED_SHAPE = (180, 90, 12, 13)
LEAD_MONTH = 3
LEAD_INDEX = LEAD_MONTH - 1

# The four selected variables have zero-based indices 0, 7, 9 and 12.
METRICS = (
    ("nino_spei", "cor(Nino 3.4, SPEI)", 0),
    ("persistence", "SPEI persistence", 7),
    ("aridity", "Aridity", 9),
    ("variance", "SPEI variance", 12),
)

AGREEMENT_THRESHOLD = 0.80
AUTO_LIMIT_QUANTILE = 98.0
MIN_COLOR_LIMIT = 0.05
SAVE_DPI = 600
STIPPLE_STRIDE = 1
STIPPLE_SIZE = 1.6
STIPPLE_ALPHA = 0.82

# "auto" uses the land mask to assess latitude orientation. Other options are
# "north_to_south" and "south_to_north".
LATITUDE_ORDER = "south_to_north"


# =============================================================================
# 2. Read data and check orientation.
# =============================================================================
def mean_file_path(scenario: str) -> Path:
    return DATA_DIR / f"{scenario}_attribution_factors_change_ens_mean.mat"


def consistency_file_path(scenario: str) -> Path:
    return DATA_DIR / f"{scenario}_attribution_factors_change_consistency.mat"


def load_land_mask() -> np.ndarray:
    if not LAND_MASK_PATH.is_file():
        raise FileNotFoundError(f"Land mask not found: {LAND_MASK_PATH}")
    with np.load(LAND_MASK_PATH) as archive:
        key = "data" if "data" in archive.files else archive.files[0]
        mask = np.asarray(archive[key]).squeeze()
    if mask.shape == (180, 90):
        mask = mask.T
    if mask.shape != (90, 180):
        raise ValueError(f"Land mask must have shape (90, 180), found {mask.shape}.")
    return mask == 1


def load_mat_array(path: Path, variable_name: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"MAT file not found: {path}")
    data = sio.loadmat(path)
    if variable_name not in data:
        visible = {
            key: np.asarray(value).shape
            for key, value in data.items()
            if not key.startswith("__")
        }
        raise KeyError(
            f"{path}: variable {variable_name!r} is missing. Available variables: {visible}"
        )
    array = np.asarray(data[variable_name], dtype=np.float64)
    if array.shape != EXPECTED_SHAPE:
        raise ValueError(
            f"{path.name}/{variable_name} requires shape {EXPECTED_SHAPE}, found {array.shape}."
        )
    return array


def orientation_score(field: np.ndarray, land_mask: np.ndarray) -> float:
    """Score latitude orientation by agreement between valid values and the land mask."""
    finite = np.isfinite(field)
    land_match = np.count_nonzero(finite & land_mask)
    ocean_match = np.count_nonzero((~finite) & (~land_mask))
    return float(land_match + ocean_match)


def orient_field(
    field_lon_lat: np.ndarray,
    land_mask: np.ndarray,
    force_flip: bool | None = None,
) -> tuple[np.ndarray, bool]:
    """Convert [lon, lat] to north-to-south [lat, lon] and report any latitude flip."""
    field = np.asarray(field_lon_lat, dtype=np.float64).T
    if field.shape != land_mask.shape:
        raise ValueError(f"Transposed shape {field.shape} differs from land mask {land_mask.shape}.")

    if force_flip is not None:
        return (np.flipud(field) if force_flip else field), force_flip
    if LATITUDE_ORDER == "north_to_south":
        return field, False
    if LATITUDE_ORDER == "south_to_north":
        return np.flipud(field), True
    if LATITUDE_ORDER != "auto":
        raise ValueError(
            "LATITUDE_ORDER must be 'auto', 'north_to_south' or 'south_to_north'."
        )

    native_score = orientation_score(field, land_mask)
    flipped_score = orientation_score(np.flipud(field), land_mask)
    flip = flipped_score > native_score
    return (np.flipud(field) if flip else field), flip


def load_selected_fields(
    scenario: str,
    land_mask: np.ndarray,
) -> Dict[str, Dict[str, np.ndarray]]:
    mean_array = load_mat_array(mean_file_path(scenario), MEAN_VARIABLE_NAME)
    consistency_array = load_mat_array(
        consistency_file_path(scenario), CONSISTENCY_VARIABLE_NAME
    )

    result: Dict[str, Dict[str, np.ndarray]] = {}
    orientation_message_printed = False
    for key, _title, variable_index in METRICS:
        mean_raw = mean_array[:, :, LEAD_INDEX, variable_index]
        consistency_raw = consistency_array[:, :, LEAD_INDEX, variable_index]
        mean_field, flipped = orient_field(mean_raw, land_mask)
        consistency_field, _ = orient_field(
            consistency_raw, land_mask, force_flip=flipped
        )
        if not orientation_message_printed:
            print(
                f"{scenario.upper()} latitude orientation:"
                + ("flipped north to south" if flipped else "no flip required")
            )
            orientation_message_printed = True

        mean_field = np.where(land_mask, mean_field, np.nan).astype(np.float32)
        consistency_field = np.where(
            land_mask, consistency_field, np.nan
        ).astype(np.float32)
        result[key] = {
            "mean": mean_field,
            "consistency": consistency_field,
        }

    del mean_array, consistency_array
    return result


# =============================================================================
# 3. Colour scales and area statistics.
# =============================================================================
def nice_ceiling(value: float) -> float:
    if not np.isfinite(value) or value <= 0:
        return MIN_COLOR_LIMIT
    if value <= 0.10:
        step = 0.01
    elif value <= 0.50:
        step = 0.05
    elif value <= 2.0:
        step = 0.10
    elif value <= 10.0:
        step = 0.50
    else:
        step = 1.0
    return max(MIN_COLOR_LIMIT, math.ceil(value / step) * step)


def determine_metric_limits(
    all_fields: Dict[str, Dict[str, Dict[str, np.ndarray]]],
) -> Dict[str, float]:
    limits: Dict[str, float] = {}
    for key, _title, _index in METRICS:
        values = []
        for scenario, _label in SCENARIOS:
            field = all_fields[scenario][key]["mean"]
            valid = np.abs(field[np.isfinite(field)])
            if valid.size:
                values.append(valid)
        if not values:
            limits[key] = MIN_COLOR_LIMIT
            continue
        percentile = float(
            np.nanpercentile(np.concatenate(values), AUTO_LIMIT_QUANTILE)
        )
        limits[key] = nice_ceiling(percentile)
    return limits


def make_change_colormap(levels: np.ndarray) -> mcolors.Colormap:
    # Use red for negative changes, blue for positive changes and near-white around zero.
    colors = (
        "#67001f", "#b2182b", "#d73027", "#f46d43", "#fdae61",
        "#f7f6f2", "#d9eaf2", "#abd9e9", "#74add1", "#4575b4",
        "#313695",
    )
    continuous = mcolors.LinearSegmentedColormap.from_list(
        "key_variable_change", colors, N=256
    )
    centers = 0.5 * (levels[:-1] + levels[1:])
    fractions = (centers - levels[0]) / (levels[-1] - levels[0])
    cmap = mcolors.ListedColormap(
        continuous(fractions), name="key_variable_change_discrete"
    )
    cmap.set_under("#4d0015")
    cmap.set_over("#17245a")
    return cmap


# =============================================================================
# 4. Plotting.
# =============================================================================
def draw_map_panel(
    fig: plt.Figure,
    grid_position,
    field: np.ndarray,
    consistency: np.ndarray,
    land_mask: np.ndarray,
    cmap: mcolors.Colormap,
    norm: mcolors.Normalize,
    letter: str,
    column_title: str = "",
    row_title: str = "",
):
    ax = fig.add_subplot(grid_position, projection=ccrs.Robinson())
    ax.set_global()
    projection = ccrs.Robinson()
    ax.set_ylim(
        projection.transform_point(0, -60, ccrs.PlateCarree())[1],
        projection.transform_point(0, 90, ccrs.PlateCarree())[1],
    )

    nlat, nlon = field.shape
    lon_edges = np.linspace(-180.0, 180.0, nlon + 1)
    lat_edges = np.linspace(90.0, -90.0, nlat + 1)
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])

    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        np.ma.masked_invalid(field),
        cmap=cmap,
        norm=norm,
        shading="flat",
        rasterized=True,
        transform=ccrs.PlateCarree(),
        zorder=1,
    )

    robust = (
        land_mask
        & np.isfinite(consistency)
        & (consistency >= AGREEMENT_THRESHOLD)
    )
    rr, cc = np.where(robust)
    keep = (rr % STIPPLE_STRIDE == 0) & (cc % STIPPLE_STRIDE == 0)
    ax.scatter(
        lon_centers[cc[keep]],
        lat_centers[rr[keep]],
        s=STIPPLE_SIZE,
        marker=".",
        color="black",
        linewidths=0,
        alpha=STIPPLE_ALPHA,
        transform=ccrs.PlateCarree(),
        zorder=5,
    )

    # Draw ocean and lake masks over coastal stippling, with coastlines on top.
    ax.add_feature(
        cfeature.OCEAN.with_scale("110m"),
        facecolor="white",
        edgecolor="none",
        zorder=5.2,
    )
    ax.add_feature(
        cfeature.LAKES.with_scale("110m"),
        facecolor="white",
        edgecolor="#333333",
        linewidth=0.22,
        zorder=5.3,
    )
    ax.add_feature(
        cfeature.COASTLINE.with_scale("110m"),
        edgecolor="#222222",
        linewidth=0.50,
        zorder=5.5,
    )
    ax.spines["geo"].set_linewidth(0.8)
    ax.spines["geo"].set_edgecolor("#333333")

    ax.text(
        -0.012,
        1.02,
        letter,
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )
    if column_title:
        ax.text(
            0.50,
            1.025,
            column_title,
            transform=ax.transAxes,
            fontsize=13.5,
            fontweight="bold",
            ha="center",
            va="bottom",
            clip_on=False,
        )
    if row_title:
        ax.text(
            -0.095,
            0.50,
            row_title,
            transform=ax.transAxes,
            rotation=90,
            fontsize=12.0,
            fontweight="semibold",
            ha="center",
            va="center",
            clip_on=False,
        )

    return mesh


def plot_figure(
    all_fields: Dict[str, Dict[str, Dict[str, np.ndarray]]],
    land_mask: np.ndarray,
) -> Path:
    limits = determine_metric_limits(all_fields)
    print("\nSymmetric colour limits for the four metrics:")
    for key, title, _index in METRICS:
        print(f"  {title}: {-limits[key]:.4g} ~ {limits[key]:.4g}")

    # Use compact vertical spacing for the four rows of Robinson maps.
    fig = plt.figure(figsize=(14.8, 9.6), facecolor="white")
    grid = fig.add_gridspec(
        nrows=len(METRICS),
        ncols=len(SCENARIOS) + 1,
        width_ratios=(1.0, 1.0, 1.0, 0.030),
        left=0.075,
        right=0.94,
        bottom=0.070,
        top=0.965,
        wspace=0.045,
        hspace=0.025,
    )

    letters = iter(string.ascii_lowercase)
    for row, (metric_key, metric_title, _index) in enumerate(METRICS):
        limit = limits[metric_key]
        levels = np.linspace(-limit, limit, 17)
        cmap = make_change_colormap(levels)
        norm = mcolors.BoundaryNorm(levels, cmap.N)
        row_mesh = None
        for column, (scenario, scenario_label) in enumerate(SCENARIOS):
            metric = all_fields[scenario][metric_key]
            row_mesh = draw_map_panel(
                fig=fig,
                grid_position=grid[row, column],
                field=metric["mean"],
                consistency=metric["consistency"],
                land_mask=land_mask,
                cmap=cmap,
                norm=norm,
                letter=next(letters),
                column_title=scenario_label if row == 0 else "",
                row_title=metric_title if column == 0 else "",
            )

        # Create a shorter, narrower colour bar inside each GridSpec slot.
        colorbar_slot = fig.add_subplot(grid[row, -1])
        colorbar_slot.set_axis_off()
        slot_position = colorbar_slot.get_position()
        bar_height = slot_position.height * 0.58
        bar_width = slot_position.width * 0.60
        colorbar_axis = fig.add_axes(
            [
                slot_position.x0 + slot_position.width * 0.30,
                slot_position.y0 + (slot_position.height - bar_height) / 2,
                bar_width,
                bar_height,
            ]
        )
        colorbar = fig.colorbar(
            row_mesh,
            cax=colorbar_axis,
            orientation="vertical",
            extend="both",
        )
        colorbar.set_ticks([-limit, 0.0, limit])
        colorbar.ax.tick_params(labelsize=8.5, length=3)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=SAVE_DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return OUTPUT_PATH


def main() -> None:
    land_mask = load_land_mask()
    all_fields: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for scenario, _label in SCENARIOS:
        print(f"Reading {scenario.upper()} ...")
        all_fields[scenario] = load_selected_fields(scenario, land_mask)

    output = plot_figure(all_fields, land_mask)
    print(f"\nFigure saved: {output}")


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
