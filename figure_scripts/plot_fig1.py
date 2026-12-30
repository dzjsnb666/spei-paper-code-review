# -*- coding: utf-8 -*-
from os import environ as _spei_environ
from os.path import join as _spei_join
import os
import sys
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import gc

# Compatibility workaround for SSL errors when downloading coastline data on Windows.

# ===============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "figures_absolute_prediction")
ERA5_ABSOLUTE_RESULT_ROOT = os.path.join(
    PROJECT_ROOT, "results-absolute-era5-finetune-detrend_rebuild", "ERA5_Finetune"
)
CMIP6_HISTORICAL_ABSOLUTE_RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "results-absolute-cmip6-historical-finetune-detrend",
    "CMIP6_Finetune-12-12",
)

# =====================================================================
# Data loading and metric utilities.
# =====================================================================
def calculate_grid_nse(targets, preds, time_axis=0):
    obs_mean = np.mean(targets, axis=time_axis, keepdims=True)
    numerator = np.sum((targets - preds) ** 2, axis=time_axis)
    denominator = np.sum((targets - obs_mean) ** 2, axis=time_axis)
    with np.errstate(divide='ignore', invalid='ignore'):
        nse = 1.0 - (numerator / denominator)
    nse[denominator == 0] = np.nan
    return nse


def load_and_ensemble_era5_nse(models, base_dir, mask_bool, predict_step=12):
    all_model_nse = []
    for model in models:
        npz_path = os.path.join(base_dir, model, "era5_predictions.npz")
        if not os.path.exists(npz_path): continue
        data = np.load(npz_path)
        preds, targets = data['preds'], data['targets']
        nse_results = [calculate_grid_nse(targets[:, t, 0, :, :], preds[:, t, 0, :, :]) for t in range(predict_step)]
        all_model_nse.append(np.stack(nse_results, axis=0))
        data.close()
        del preds, targets, data
        gc.collect()

    all_model_nse = np.stack(all_model_nse, axis=0)
    ensemble_mean_nse = np.nanmean(all_model_nse, axis=0)
    for t in range(predict_step):
        ensemble_mean_nse[t] = np.where(mask_bool, ensemble_mean_nse[t], np.nan)
    return ensemble_mean_nse


def load_and_ensemble_cmip6_nse(dl_models, mask_bool, predict_step=12):
    sample_dl_dir = os.path.join(CMIP6_HISTORICAL_ABSOLUTE_RESULT_ROOT, dl_models[0])
    if not os.path.exists(sample_dl_dir):
        raise FileNotFoundError(f"CMIP6 prediction directory not found: {sample_dl_dir}. Check the configured path.")

    cmip6_dirs = [d for d in os.listdir(sample_dl_dir) if d.endswith('_-12-12')]
    cmip6_models = [d.replace('_-12-12', '') for d in cmip6_dirs]
    cmip6_models.sort()

    excluded_models = {
        "BCC-CSM2-MR",
        "CanESM5",
        "CAS-ESM2-0",
        "EC-Earth3",
        "EC-Earth3-Veg",
        "MPI-ESM1-2-HR",
    }
    if len(cmip6_models) != 16 or not excluded_models.issubset(cmip6_models):
        raise ValueError("The CMIP6 model list differs from Figure 2. Check the data directory.")
    kept_cmip6_models = [m for m in cmip6_models if m not in excluded_models]

    all_nse = []
    total_files = len(dl_models) * len(kept_cmip6_models)
    current_idx = 0

    for dl_model in dl_models:
        for cmip6_model in kept_cmip6_models:
            current_idx += 1
            npz_path = os.path.join(
                CMIP6_HISTORICAL_ABSOLUTE_RESULT_ROOT,
                dl_model,
                f"{cmip6_model}_-12-12",
                f"{cmip6_model}_predictions.npz",
            )
            if not os.path.exists(npz_path): continue

            print(f"[{current_idx}/{total_files}] Computing {dl_model} - {cmip6_model} ...")
            data = np.load(npz_path)
            preds, targets = data['preds'], data['targets']
            nse_results = [calculate_grid_nse(targets[:, t, 0, :, :], preds[:, t, 0, :, :]) for t in
                           range(predict_step)]
            all_nse.append(np.stack(nse_results, axis=0))
            data.close()
            del preds, targets, data
            gc.collect()

    all_nse = np.stack(all_nse, axis=0)
    ensemble_mean_nse = np.nanmean(all_nse, axis=0)
    for t in range(predict_step):
        ensemble_mean_nse[t] = np.where(mask_bool, ensemble_mean_nse[t], np.nan)
    return ensemble_mean_nse


# =====================================================================
# Plotting utilities.
# =====================================================================
def draw_single_panel(fig, gs_loc, nse_data, lons, lats, title, panel_letter, cmap, norm, vmin, vmax, levels,
                      show_title=False):
    ax = fig.add_subplot(gs_loc, projection=ccrs.Robinson())
    ax.set_global()

    proj = ccrs.Robinson()
    y_min = proj.transform_point(0, -60, ccrs.PlateCarree())[1]
    y_max = proj.transform_point(0, 90, ccrs.PlateCarree())[1]
    ax.set_ylim(y_min, y_max)

    # Use grid-cell boundaries for pcolormesh. Each 2-degree cell occupies
    # its geographic footprint, reducing colour spill across coastlines.
    valid_mask = np.isfinite(nse_data)
    valid_nse_pixels = nse_data[valid_mask]
    # Grid-cell area scales with cos(latitude) on the 2-degree grid.
    # Use the same land-area weights for means, histogram frequencies and reference lines.
    lat_centers = 0.5 * (np.asarray(lats[:-1]) + np.asarray(lats[1:]))
    if lat_centers.size != nse_data.shape[0]:
        raise ValueError(
            f"Latitude coordinates do not match the NSE rows: lat={lat_centers.size},"
            f"nse={nse_data.shape[0]}"
        )
    area_weights = np.broadcast_to(
        np.cos(np.deg2rad(lat_centers))[:, None], nse_data.shape
    )
    valid_weights = area_weights[valid_mask]
    total_valid_area = np.sum(valid_weights)
    if valid_nse_pixels.size == 0 or total_valid_area <= 0:
        raise ValueError("No valid land NSE cells are available for area-weighted statistics.")
    masked_nse = np.ma.masked_invalid(nse_data)

    mesh = ax.pcolormesh(
        lons, lats, masked_nse,
        transform=ccrs.PlateCarree(), cmap=cmap, norm=norm,
        shading='flat', rasterized=True, zorder=1
    )

    # Mask ocean and lake portions of coastal cells using Natural Earth polygons
    # from the same source as the coastlines.
    ax.add_feature(cfeature.OCEAN.with_scale('110m'), facecolor='white', edgecolor='none', zorder=2)
    ax.add_feature(cfeature.LAKES.with_scale('110m'), facecolor='white', edgecolor='black', linewidth=0.25, zorder=2.1)
    ax.add_feature(cfeature.COASTLINE.with_scale('110m'), linewidth=0.5, edgecolor='black', zorder=3)
    ax.spines['geo'].set_edgecolor('black')
    ax.spines['geo'].set_linewidth(1.0)

    # Place panel labels and titles close to the upper map boundary.
    ax.text(-0.01, 1.015, panel_letter, transform=ax.transAxes, fontsize=22,
            fontweight='bold', va='bottom', ha='left', clip_on=False)

    if show_title:
        ax.text(0.5, 1.025, title, transform=ax.transAxes, fontsize=15,
                va='bottom', ha='center', clip_on=False)

    mean_nse = np.sum(valid_nse_pixels * valid_weights) / total_valid_area
    mean_nse_label = f"{mean_nse:.2f}"
    if mean_nse_label == "-0.00":
        mean_nse_label = "0.00"  # Format negative zero for display only. Retain NSE values for statistics.
    ax.text(0.65, 0.03, f"$NSE$ = {mean_nse_label}", transform=ax.transAxes, ha='left', va='bottom',
            fontsize=15, color='black', fontweight='bold',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1), zorder=4)

    # Histogram.
    # Move and shrink the inset histogram to fit beside the map projection.
    ax_hist = ax.inset_axes([0.115, 0.135, 0.15, 0.15])
    clipped_nse = np.clip(valid_nse_pixels, vmin, vmax)
    weighted_counts, edges = np.histogram(
        clipped_nse, bins=levels, weights=valid_weights
    )
    freqs = weighted_counts / total_valid_area

    for freq, e_left, e_right in zip(freqs, edges[:-1], edges[1:]):
        bin_center = (e_left + e_right) / 2
        color_idx = norm(bin_center)
        bar_color = cmap.colors[color_idx]
        ax_hist.bar(e_left, freq, width=e_right - e_left, align='edge', color=bar_color, edgecolor='black',
                    linewidth=0.4)

    ax_hist.axvline(mean_nse, color='black', linestyle='--', linewidth=1.5, zorder=5)
    ax_hist.spines['top'].set_visible(False)
    ax_hist.spines['right'].set_visible(False)
    ax_hist.set_xlim(vmin, vmax)
    ax_hist.set_xticks([0, 0.5, 1.0])
    ax_hist.tick_params(axis='x', labelsize=10)

    max_freq = max(freqs)
    if max_freq < 0.2:
        ax_hist.set_yticks([0, 0.1, 0.2])
    elif max_freq < 0.4:
        ax_hist.set_yticks([0, 0.2, 0.4])
    else:
        ax_hist.set_yticks([0, 0.2, 0.4, 0.6])
    ax_hist.tick_params(axis='y', labelsize=10)
    ax_hist.patch.set_alpha(0)

    return ax, mesh


# =====================================================================
# Assemble the 3-by-3 figure.
# =====================================================================
def plot_combined_figure():
    dl_models = ['SimVP']
    # 'ConvLSTM', 'PredRNN',, 'SwinLSTM', 'SwinST_7var315'
    mask_path = os.path.join(PROJECT_ROOT, 'era5_processed_dataset/land_sea_mask.npz')
    mask_bool = np.load(mask_path)['data'].squeeze() == 1

    # The 180-by-90 grid uses 181 longitude and 91 latitude boundaries.
    lons = np.linspace(-180.0, 180.0, 181)
    lead_indices = [0, 2, 5]
    titles = ['1-Month lead', '3-Month lead',
              '6-Month lead']

    levels = np.linspace(-0.5, 1.0, 16)  # Sixteen boundaries define fifteen colour intervals.

    # Use light grey for -0.5 to -0.1 and white for -0.1 to 0.
    # Positive values progress from pale yellow through orange to red.
    custom_colors = [
        '#d9d9d9',  # -0.5 ~ -0.4
        '#e3e3e3',  # -0.4 ~ -0.3
        '#ededed',  # -0.3 ~ -0.2
        '#f5f5f5',  # -0.2 ~ -0.1
        '#ffffff',  # -0.1 ~  0.0
        '#fff4b8',  #  0.0 ~  0.1
        '#fee08b',  #  0.1 ~  0.2
        '#fdbb6c',  #  0.2 ~  0.3
        '#fc8d59',  #  0.3 ~  0.4
        '#ef6548',  #  0.4 ~  0.5
        '#e34a33',  #  0.5 ~  0.6
        '#d73027',  #  0.6 ~  0.7
        '#bd0026',  #  0.7 ~  0.8
        '#a50f15',  #  0.8 ~  0.9
        '#800026',  #  0.9 ~  1.0
    ]

    cmap = mcolors.ListedColormap(custom_colors)
    cmap.set_under('#cfcfcf')
    cmap.set_over('#67000d')
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    vmin, vmax = -0.5, 1.0

    # Retain the 3-by-3 global maps after removing the latitude-profile column.
    # Reduce canvas width while retaining approximately the same map size.
    fig = plt.figure(figsize=(23.0, 13.45), facecolor='white')
    gs = fig.add_gridspec(
        3, 3,
        width_ratios=[1.0, 1.0, 1.0],
        height_ratios=[1.0, 1.0, 1.0],
        left=0.055, right=0.985, top=0.945, bottom=0.105,
        wspace=0.065, hspace=0.075
    )

    global_mesh = None

    # ================= ROW 1 =================
    print("\n" + "=" * 50)
    print("[1/3] Processing row 1: DL for ERA5 ...")
    nse_dl = load_and_ensemble_era5_nse(
        dl_models, ERA5_ABSOLUTE_RESULT_ROOT, mask_bool
    )
    # ERA5 and CMIP6 arrays run north to south. Pass cell boundaries.
    lats_row1 = np.linspace(90.0, -90.0, 91)

    for i, lead_idx in enumerate(lead_indices):
        ax1, global_mesh = draw_single_panel(fig, gs[0, i], nse_dl[lead_idx].copy(), lons, lats_row1, titles[i],
                                             chr(97 + i), cmap, norm, vmin, vmax, levels, show_title=True)
        if i == 0:
            ax1.text(-0.06, 0.5, "DL for ERA5", va='center', ha='center', rotation='vertical', fontsize=22,
                     transform=ax1.transAxes)

    # ================= ROW 2 =================
    print("\n" + "=" * 50)
    print("[2/3] Processing row 2: SEAS5 ...")
    mat_path = _spei_join(_spei_environ.get("SPEI_DATA_ROOT", "data"), 'seas5', 'nse_detrend.mat')
    if os.path.exists(mat_path):
        mat_data = sio.loadmat(mat_path)
        nse_seas5 = np.transpose(mat_data['nse'], (2, 1, 0))
        # The SEAS5 array runs south to north.
        lats_row2 = np.linspace(-90.0, 90.0, 91)

        for i, lead_idx in enumerate(lead_indices):
            ax2, _ = draw_single_panel(fig, gs[1, i], nse_seas5[lead_idx].copy(), lons, lats_row2, titles[i],
                                       chr(100 + i), cmap, norm, vmin, vmax, levels, show_title=False)
            if i == 0:
                ax2.text(-0.06, 0.5, "SEAS5", va='center', ha='center', rotation='vertical', fontsize=22,
                         transform=ax2.transAxes)

    # ================= ROW 3 =================
    print("\n" + "=" * 50)
    print("[3/3] Processing row 3: DL for CMIP6 ...")
    nse_cmip6 = load_and_ensemble_cmip6_nse(dl_models, mask_bool)
    lats_row3 = np.linspace(90.0, -90.0, 91)

    for i, lead_idx in enumerate(lead_indices):
        ax3, _ = draw_single_panel(fig, gs[2, i], nse_cmip6[lead_idx].copy(), lons, lats_row3, titles[i], chr(103 + i),
                                   cmap, norm, vmin, vmax, levels, show_title=False)
        if i == 0:
            ax3.text(-0.06, 0.5, "DL for CMIP6", va='center', ha='center', rotation='vertical', fontsize=22,
                     transform=ax3.transAxes)

    # ================= Colorbar & Save =================
    print("\nAssembling the figure and colour bar ...")
    cbar_ax = fig.add_axes([0.24, 0.045, 0.52, 0.014])
    if global_mesh is not None:
        # Use extend='both' to indicate values outside the displayed range.
        cbar = fig.colorbar(global_mesh, cax=cbar_ax, orientation='horizontal', extend='both')
        cbar.set_ticks([-0.5, 0, 0.5, 1.0])
        cbar.ax.tick_params(labelsize=14)

    # GridSpec defines the margins. Avoid resetting them with subplots_adjust.

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(
        OUTPUT_DIR, "Absolute_Fig1_ERA5_SEAS5_CMIP6_NSE_1_3_6_only_SimVP_rebuild.png"
    )

    # Keep the specified canvas size without additional tight bounding-box cropping.
    plt.savefig(save_path, dpi=600, facecolor='white')
    print(f"\nFigure saved to:\n{save_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_combined_figure()
