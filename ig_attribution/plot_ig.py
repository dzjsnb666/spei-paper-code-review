"""Publication-style maps and skill diagnostics for absolute SimVP attribution.

Run directly in PyCharm. Edit ig_config.py for paths and plot options.
Existing numerical IG/ablation files are read only; no model inference occurs.
"""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
import numpy as np

import ig_config as settings
from ig_utils import CHANNELS, INTERVENTIONS, lat_lon

try:
    import cartopy.crs as ccrs
except ImportError:
    ccrs = None


PERIOD_LABEL = {
    "era5": "ERA5",
    "historical": "Historical CMIP6",
    "ssp126": "SSP1-2.6",
    "ssp370": "SSP3-7.0",
    "ssp585": "SSP5-8.5",
}
PERIOD_COLOR = {
    "era5": "#436b9f",
    "historical": "#59636e",
    "ssp126": "#3a9b9a",
    "ssp370": "#d6983e",
    "ssp585": "#c75052",
}
INTERVENTION_LABEL = {
    "SPEI_recent2": "SPEI · recent 2 months",
    "SPEI_all12": "SPEI · all 12 months",
    "SM_all12": "Soil moisture · all 12 months",
    "SST_all12": "SST · all 12 months",
    "Snow_all12": "Snow · all 12 months",
    "SeaIce_all12": "Sea ice · all 12 months",
    "SST_Nino34": "SST · Niño 3.4 region",
    "SST_IOD": "SST · IOD regions",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=settings.OUTPUT_DIR)
    parser.add_argument("--figure-subdir", default=settings.PLOT_OUTPUT_SUBDIR)
    parser.add_argument("--dpi", type=int, default=settings.PLOT_DPI)
    return parser.parse_args()


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#4d5660",
        "axes.linewidth": 0.7,
        "xtick.color": "#26323a",
        "ytick.color": "#26323a",
        "text.color": "#17242e",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def attribution_cmap():
    # White at zero; no near-black low-value field.
    cmap = LinearSegmentedColormap.from_list(
        "attribution_white_teal",
        ["#ffffff", "#e8f2f2", "#c5e2e0", "#87c6c3", "#38959a", "#11596e"],
        N=256,
    )
    cmap.set_bad("white", alpha=0)
    return cmap


def timing_cmap():
    return LinearSegmentedColormap.from_list(
        "timing_white_blue", ["#ffffff", "#e8f1f7", "#a9cbe0", "#497fa8", "#234c73"]
    )


@lru_cache(maxsize=32)
def region_polygon(abbrev: str):
    if ccrs is None:
        return None
    try:
        import regionmask
    except ImportError:
        return None
    regions = regionmask.defined_regions.giorgi
    names = [str(name).upper() for name in regions.abbrevs]
    if abbrev.upper() not in names:
        return None
    return regions.polygons[names.index(abbrev.upper())]


def normalized_map(source: np.ndarray) -> np.ma.MaskedArray:
    """Show spatial shape within one channel; channel shares remain numerical."""
    source = np.asarray(source, dtype=float)
    positive = source[np.isfinite(source) & (source > 0)]
    if positive.size == 0:
        return np.ma.masked_all(source.shape)
    q = float(np.percentile(positive, settings.PLOT_MAP_QUANTILE))
    values = np.clip(source / max(q, 1e-12), 0, 1)
    values[~np.isfinite(values)] = 0
    return np.ma.masked_where(values < settings.PLOT_MAP_FLOOR, values)


@lru_cache(maxsize=1)
def land_mask() -> np.ndarray:
    """Display mask only; IG values and channel shares are not recomputed."""
    path = settings.LAND_MASK
    if not path.is_file():
        raise FileNotFoundError(f"A land mask is required for IG maps: {path}")
    with np.load(path, allow_pickle=False) as archive:
        key = "data" if "data" in archive.files else archive.files[0]
        land = np.asarray(archive[key]).squeeze()
    if land.shape == (180, 90):
        land = land.T
    if land.shape != (90, 180):
        raise ValueError(f"Land mask must have shape (90,180), found {land.shape}.")
    return land == 1


def draw_source_map(fig, slot, source, title, region, cmap, norm):
    lat, lon = lat_lon()
    data = normalized_map(source)
    if ccrs is None:
        ax = fig.add_subplot(slot)
        ax.imshow(data, origin="upper", extent=(-180, 180, -90, 90),
                  cmap=cmap, norm=norm, interpolation="nearest", aspect="auto")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-65, 90)
        ax.set_xticks([-120, 0, 120])
        ax.set_yticks([-60, 0, 60])
        ax.tick_params(labelsize=7, length=2)
    else:
        ax = fig.add_subplot(slot, projection=ccrs.Robinson())
        ax.set_global()
        ax.set_facecolor("white")
        ax.pcolormesh(lon, lat, data, transform=ccrs.PlateCarree(),
                      cmap=cmap, norm=norm, shading="nearest",
                      edgecolors="none", rasterized=True, zorder=2)
        ax.coastlines(resolution="110m", color="#58616a", linewidth=0.48, zorder=3)
        polygon = region_polygon(region)
        if polygon is not None:
            ax.add_geometries([polygon], ccrs.PlateCarree(), facecolor="none",
                              edgecolor="#a93440", linewidth=1.15, zorder=4)
        if "geo" in ax.spines:
            ax.spines["geo"].set_edgecolor("#aab4bb")
            ax.spines["geo"].set_linewidth(0.6)
    ax.set_title(title, loc="left", pad=5, fontweight="semibold")
    return ax


def plot_ig(path: Path, figure_dir: Path, dpi: int):
    with np.load(path) as data:
        maps = np.asarray(data["abs_map"], dtype=float)
        lag = np.asarray(data["lag_abs"], dtype=float)
        shares = np.asarray(data["channel_share"], dtype=float)
        region = str(data["region"]) if "region" in data else path.stem.split("_")[1]
    if maps.shape != (5, 90, 180) or lag.shape != (12, 5):
        raise ValueError(f"Unexpected IG arrays in {path}: maps={maps.shape}, lag={lag.shape}")

    cmap = attribution_cmap()
    norm = PowerNorm(gamma=0.78, vmin=0, vmax=1)
    fig = plt.figure(figsize=(13.6, 7.2), facecolor="white")
    grid = fig.add_gridspec(2, 3, left=0.045, right=0.965,
                            bottom=0.16, top=0.965, wspace=0.055, hspace=0.10)
    land = land_mask()
    for index, (channel, share) in enumerate(zip(CHANNELS, shares)):
        shown_channel = "Sea ice" if channel == "SeaIce" else channel
        title = f"{chr(97 + index)}   {shown_channel}  ·  {100 * share:.1f}%"
        display_domain = land if channel in ("SPEI", "SM", "Snow") else ~land
        # The mask affects displayed maps only. Attribution shares use the original IG summaries.
        display_map = np.where(display_domain, maps[index], np.nan)
        draw_source_map(fig, grid[index // 3, index % 3], display_map,
                        title, region, cmap, norm)

    ax = fig.add_subplot(grid[1, 2])
    lag_share = 100 * lag / max(float(np.sum(lag)), 1e-12)
    heat_max = max(3.0, float(np.percentile(lag_share, 99)))
    heat = ax.imshow(lag_share, origin="upper", cmap=timing_cmap(),
                     norm=PowerNorm(gamma=0.65, vmin=0, vmax=heat_max),
                     aspect="auto")
    ax.set_xticks(range(5), ["SPEI", "SM", "SST", "Snow", "Sea ice"],
                  rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(12), [str(x) for x in range(12, 0, -1)], fontsize=8)
    ax.set_ylabel("Input month (12 = earliest, 1 = latest)", fontsize=8.5)
    ax.set_title("f   Input timing · t−11 to t", loc="left", pad=5,
                 fontweight="semibold")
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 12, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    cbar = fig.colorbar(heat, ax=ax, fraction=0.043, pad=0.025, shrink=0.92)
    cbar.set_label("Share of total |IG| (%)", fontsize=8)
    cbar.ax.tick_params(labelsize=8, length=2)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    color_ax = fig.add_axes([0.27, 0.065, 0.46, 0.018])
    cb = fig.colorbar(sm, cax=color_ax, orientation="horizontal")
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1])
    cb.set_label("Within-variable spatial |IG| (relative intensity)",
                 labelpad=5, fontsize=9)
    cb.ax.tick_params(labelsize=8, length=2)
    figure_dir.mkdir(parents=True, exist_ok=True)
    out = figure_dir / f"ig_{path.stem}.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(out)


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def finite_float(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def plot_ablation(root: Path, figure_dir: Path, dpi: int):
    rows = read_csv(root / "summary" / "ablation_equal_model_means.csv")
    paired = read_csv(root / "summary" / "ablation_future_minus_historical_paired.csv")
    keys = sorted({(row["region"], int(row["lead"])) for row in rows})
    period_order = ("historical", "ssp126", "ssp370", "ssp585", "era5")
    future_order = ("ssp126", "ssp370", "ssp585")
    for region, lead in keys:
        subset = [row for row in rows if row["region"] == region and int(row["lead"]) == lead]
        paired_subset = [row for row in paired if row["region"] == region and int(row["lead"]) == lead]
        interventions = [name for name in INTERVENTIONS
                         if any(row["intervention"] == name for row in subset)]
        periods = [period for period in period_order
                   if any(row["period"] == period for row in subset)]
        if not interventions or not periods:
            continue
        y_base = np.arange(len(interventions), dtype=float)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), sharey=True, facecolor="white")
        fig.subplots_adjust(left=0.205, right=0.96, bottom=0.14, top=0.82, wspace=0.14)

        lookup = {(row["period"], row["intervention"]): row for row in subset}
        for j, period in enumerate(periods):
            offset = (j - (len(periods) - 1) / 2) * 0.125
            for i, intervention in enumerate(interventions):
                row = lookup.get((period, intervention))
                if row is None:
                    continue
                mean = finite_float(row["mean_nse_drop"], np.nan)
                if not np.isfinite(mean):
                    continue
                spread = finite_float(row["sd_nse_drop_models"])
                axes[0].errorbar(mean, y_base[i] + offset, xerr=spread,
                                 fmt="o", color=PERIOD_COLOR[period], markersize=4.6,
                                 elinewidth=0.9, capsize=1.9, capthick=0.9,
                                 zorder=3)

        pair_lookup = {(row["future_period"], row["intervention"]): row
                       for row in paired_subset}
        for j, period in enumerate(future_order):
            offset = (j - 1) * 0.15
            for i, intervention in enumerate(interventions):
                row = pair_lookup.get((period, intervention))
                if row is None:
                    continue
                mean = finite_float(row["future_minus_historical_nse_drop"], np.nan)
                if not np.isfinite(mean):
                    continue
                spread = finite_float(row["sd_paired_nse_change"])
                axes[1].errorbar(mean, y_base[i] + offset, xerr=spread,
                                 fmt="o", color=PERIOD_COLOR[period], markersize=4.6,
                                 elinewidth=0.9, capsize=1.9, capthick=0.9,
                                 zorder=3)

        for ax in axes:
            for i in range(len(interventions)):
                if i % 2 == 0:
                    ax.axhspan(i - 0.5, i + 0.5, color="#f5f8f8", zorder=0)
            ax.axvline(0, color="#58636b", linewidth=0.8, zorder=1)
            ax.grid(axis="x", color="#dce4e6", linewidth=0.55, zorder=1)
            ax.set_axisbelow(True)
            ax.set_ylim(-0.6, len(interventions) - 0.4)
            ax.invert_yaxis()
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", labelsize=8.5)
        axes[0].set_yticks(y_base, [INTERVENTION_LABEL.get(name, name)
                                   for name in interventions], fontsize=9)
        axes[0].set_title("a   Skill loss after input replacement", loc="left",
                          fontweight="semibold", pad=10)
        axes[1].set_title("b   Future minus historical", loc="left",
                          fontweight="semibold", pad=10)
        axes[0].set_xlabel("NSE(full input) − NSE(replaced input)")
        axes[1].set_xlabel("Change in NSE loss")

        handles = [Line2D([0], [0], marker="o", linestyle="none", markersize=6,
                          color=PERIOD_COLOR[period], label=PERIOD_LABEL[period])
                   for period in periods]
        fig.legend(handles=handles, ncol=len(handles), frameon=False,
                   loc="upper center", bbox_to_anchor=(0.52, 0.985), fontsize=9)
        figure_dir.mkdir(parents=True, exist_ok=True)
        out = figure_dir / f"ablation_{region}_lead{lead}.png"
        fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
        print(out)


def main():
    args = parse_args()
    set_style()
    args.output_dir = args.output_dir.resolve()
    ig_paths = sorted((args.output_dir / "summary" / "ig").glob("*.npz"))
    ablation_rows = read_csv(args.output_dir / "summary" / "ablation_equal_model_means.csv")
    if not ig_paths and not ablation_rows:
        raise SystemExit(
            "No plottable summaries were found.\n"
            f"Summary directory: {args.output_dir / 'summary'}\n"
            "Run compute_ig.py and aggregate_ig.py first."
        )
    figure_dir = args.output_dir / args.figure_subdir
    print(f"IG summary files: {len(ig_paths)}. Ablation summary rows: {len(ablation_rows)}.")
    print(f"Figure output directory: {figure_dir}")
    for path in ig_paths:
        plot_ig(path, figure_dir, args.dpi)
    plot_ablation(args.output_dir, figure_dir, args.dpi)
    print("Plotting complete.")


if __name__ == "__main__":
    main()
