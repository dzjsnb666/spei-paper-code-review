# -*- coding: utf-8 -*-
"""Figure 3 reference implementation: thirteen-factor correlations and the three highest-ranked RF factors.
Reference implementation under review. See rf_review_pending/README.md.
The adopted manuscript describes a 30% holdout and 100 reshuffles.
This reference uses a 20% holdout, explained variance and five permutation
repeats. Its ranking function does not implement the stated significance test.
"""
from __future__ import annotations

import os
import string

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

from rf_analysis import CACHE_DIR, FACTOR_NAMES, LEADS, OUTPUT_DIR, PERIODS, build_pooled_region_samples, fit_random_forest, giorgi_region_mask, load_land_mask, permutation_ranking, safe_pearson_columns


SAVE_DPI = 600
CACHE_VERSION = 4
CACHE_PATH = CACHE_DIR / f"dominant_factors_region_v{CACHE_VERSION}.npz"
FORCE_RECOMPUTE = os.environ.get("RF_RECOMPUTE", "0") == "1"

# Trim the darkest 10% from each end of RdYlBu_r.
_BASE_CMAP = plt.get_cmap("RdYlBu_r")
LIGHT_CMAP = LinearSegmentedColormap.from_list(
    "RdYlBu_r_light", _BASE_CMAP(np.linspace(0.10, 0.90, 256)),
)


def main() -> None:
    land_mask = load_land_mask()
    region_mask, region_numbers, region_abbrevs = giorgi_region_mask()
    ranking_array = np.full(
        (len(PERIODS), len(LEADS), len(region_numbers), len(FACTOR_NAMES)),
        -1, dtype=np.int16,
    )
    scores = np.full(
        (len(PERIODS), len(LEADS), len(region_numbers)), np.nan, dtype=np.float32,
    )

    if CACHE_PATH.is_file() and not FORCE_RECOMPUTE:
        with np.load(CACHE_PATH) as cached:
            correlations = np.asarray(cached["correlations"], dtype=np.float32)
            ranking_array = np.asarray(cached["rankings"], dtype=np.int16)
            if "scores" in cached.files:
                scores = np.asarray(cached["scores"], dtype=np.float32)
        print(f"Reading cache: {CACHE_PATH}")
    else:
        correlations = np.full((4, 3, 13, len(region_numbers)), np.nan, np.float32)

        for row, (period_key, period_label, suffix) in enumerate(PERIODS):
            for column, lead in enumerate(LEADS):
                print(f"\n{period_label}, lead={lead}")
                for region_index, (number, abbreviation) in enumerate(zip(region_numbers, region_abbrevs)):
                    x, y = build_pooled_region_samples(
                        period_key, suffix, lead, region_mask, number, land_mask
                    )
                    fitted = fit_random_forest(x, y)
                    if fitted is None:
                        print(f"  {abbreviation}: insufficient samples, n={y.size}.")
                        continue
                    # Compute heatmap correlations from valid original pairs after quantile clipping.
                    # Retain NaN values rather than replacing them with medians for these correlations.
                    x_robust = fitted.clip_x_preserve_nan(x)
                    y_robust = np.clip(y, fitted.y_low, fitted.y_high)
                    correlations[row, column, :, region_index] = safe_pearson_columns(
                        x_robust, y_robust
                    )
                    ranking = permutation_ranking(fitted)
                    ranking_array[row, column, region_index] = ranking
                    scores[row, column, region_index] = fitted.score
                    print(
                        f"  {abbreviation}: n={y.size}, EV={fitted.score:.2f}%, "
                        f"top3={ranking[:3].tolist()}"
                    )
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            CACHE_PATH, correlations=correlations, rankings=ranking_array,
            scores=scores,
        )
        print(f"Computation cache saved: {CACHE_PATH}")

    fig, axes = plt.subplots(4, 3, figsize=(13.6, 10.0), sharex=True, sharey=True)
    letters = iter(string.ascii_lowercase)
    image = None
    for row, (_period_key, period_label, _suffix) in enumerate(PERIODS):
        for column, lead in enumerate(LEADS):
            ax = axes[row, column]
            matrix = correlations[row, column]
            image = ax.imshow(
                matrix, cmap=LIGHT_CMAP, vmin=-1.0, vmax=1.0,
                aspect="auto", interpolation="nearest", origin="upper",
            )
            for region_index in range(len(region_numbers)):
                ranking = ranking_array[row, column, region_index]
                if ranking[0] < 0:
                    continue
                rank_by_factor = {int(factor): rank for rank, factor in enumerate(ranking)}
                for factor_index in range(len(FACTOR_NAMES)):
                    rank = rank_by_factor[factor_index]
                    if rank == 0:
                        ax.scatter(region_index, factor_index, marker="o", s=27,
                                   facecolors="none", edgecolors="black", linewidths=0.7)
                    elif rank == 1:
                        ax.scatter(region_index, factor_index, marker="^", s=29,
                                   facecolors="none", edgecolors="black", linewidths=0.7)
                    elif rank == 2:
                        ax.scatter(region_index, factor_index, marker="s", s=26,
                                   facecolors="none", edgecolors="black", linewidths=0.7)
                    else:
                        ax.scatter(region_index, factor_index, marker=".", s=7,
                                   color="black", linewidths=0)

            ax.set_xticks(np.arange(len(region_abbrevs)))
            ax.set_yticks(np.arange(len(FACTOR_NAMES)))
            # With shared axes, set label visibility rather than clearing tick labels,
            # because clearing them also changes the shared formatter.
            ax.set_xticklabels(
                region_abbrevs, rotation=55, ha="right", fontsize=7.1,
            )
            ax.set_yticklabels(FACTOR_NAMES, fontsize=7.2)
            ax.tick_params(
                axis="x", bottom=(row == len(PERIODS) - 1),
                labelbottom=(row == len(PERIODS) - 1),
            )
            ax.tick_params(
                axis="y", left=(column == 0), labelleft=(column == 0),
            )
            ax.tick_params(length=0)
            ax.text(0.0, 1.035, next(letters), transform=ax.transAxes,
                    fontsize=15, fontweight="bold", va="bottom")
            if row == 0:
                ax.set_title(f"{lead}-Month lead", fontsize=12.5, pad=8)

    fig.subplots_adjust(left=0.19, right=0.99, bottom=0.145, top=0.965,
                        wspace=0.045, hspace=0.18)
    # Place region labels in a separate margin beside the thirteen factor names.
    for row, (_period_key, period_label, _suffix) in enumerate(PERIODS):
        position = axes[row, 0].get_position()
        fig.text(
            0.062, 0.5 * (position.y0 + position.y1), period_label,
            rotation=90, fontsize=11.5, fontweight="bold",
            ha="center", va="center",
        )
    colorbar_axis = fig.add_axes([0.20, 0.065, 0.48, 0.020])
    colorbar = fig.colorbar(image, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label("Correlation with NSE", fontsize=10.5)
    colorbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])

    legend_handles = [
        Line2D([], [], marker="o", linestyle="None", markerfacecolor="none",
               markeredgecolor="black", label="First dominant factor"),
        Line2D([], [], marker="^", linestyle="None", markerfacecolor="none",
               markeredgecolor="black", label="Second dominant factor"),
        Line2D([], [], marker="s", linestyle="None", markerfacecolor="none",
               markeredgecolor="black", label="Third dominant factor"),
        Line2D([], [], marker=".", linestyle="None", color="black",
               label="Other factors"),
    ]
    fig.legend(handles=legend_handles, loc="lower right", bbox_to_anchor=(0.985, 0.035),
               ncol=2, frameon=False, fontsize=8.5)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "RF_Attribution_Correlation_DominantFactors_21Regions.png"
    fig.savefig(output, dpi=SAVE_DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure saved: {output}")


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
