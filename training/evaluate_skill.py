# -*- coding: utf-8 -*-
"""Recompute grid-cell temporal correlation and NSE and their land-area means.

Run directly on the data host. SimVP is selected by default.
Set MODELS_TO_EVALUATE to MODEL_NAMES to evaluate all five models.
Read existing prediction NPZ files and write CSV/PNG outputs to a separate directory.

Compute r and NSE along the test-sample axis at each land cell and lead.
Area-average valid cells using cosine-latitude weights. For CMIP6 ensembles,
combine fields first using Fisher-z for r and arithmetic averaging for NSE.
"""
from __future__ import annotations

import csv
import gc
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Settings for direct execution.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_NAMES = ("ConvLSTM", "PredRNN", "SimVP", "SwinLSTM", "SwinST_7var315")
MODELS_TO_EVALUATE = ("SimVP",)  # Set to MODEL_NAMES to evaluate all five models.
SCENARIOS = ("ssp126", "ssp370", "ssp585")
EXPECTED_CMIP6_COUNT = 16
EXPECTED_SAMPLES = 337
INPUT_SHAPE = (EXPECTED_SAMPLES, 12, 1, 90, 180)

ERA5_ROOT = PROJECT_ROOT / "results-absolute-era5-finetune-detrend_rebuild" / "ERA5_Finetune"
HIST_ROOT = PROJECT_ROOT / "results-absolute-cmip6-historical-finetune-detrend" / "CMIP6_Finetune-12-12"
FUTURE_ROOT = PROJECT_ROOT / "results-absolute-cmip6-ssp-finetune-detrend"
PROJECT_MASK_PATH = PROJECT_ROOT / "era5_processed_dataset" / "land_sea_mask.npz"
OUTPUT_ROOT = PROJECT_ROOT / "evaluation_absolute_grid_area_rebuild"
# ========================================================================

PERIOD_ORDER = ("era5_rebuild", "historical", *SCENARIOS)
PERIOD_LABELS = {
    "era5_rebuild": "ERA5 rebuild (1985–2014)",
    "historical": "CMIP6 historical (1985–2014)",
    "ssp126": "SSP126 (2070–2099)",
    "ssp370": "SSP370 (2070–2099)",
    "ssp585": "SSP585 (2070–2099)",
}
COLORS = {
    "era5_rebuild": "#152e50",
    "historical": "#777777",
    "ssp126": "#3b78a1",
    "ssp370": "#d09037",
    "ssp585": "#b54646",
}
MEMBER_COLUMNS = (
    "dl_model", "period", "cmip6_model", "lead", "samples", "r_valid_land_grids",
    "nse_valid_land_grids", "r_grid_area_mean", "nse_grid_area_mean",
    "original_npz_correlation", "r_minus_original", "input_file",
)
SUMMARY_COLUMNS = (
    "dl_model", "period", "lead", "cmip6_model_count", "r_ensemble_map_area_mean",
    "nse_ensemble_map_area_mean", "r_member_area_mean_mean", "r_member_area_mean_sd",
    "nse_member_area_mean_mean", "nse_member_area_mean_sd",
    "r_valid_land_grids", "nse_valid_land_grids", "ensemble_r_method",
)


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_mask() -> tuple[np.ndarray, np.ndarray]:
    """Use the mask and latitude embedded in ERA5 rebuild outputs as the evaluation reference."""
    reference = ERA5_ROOT / "SimVP" / "era5_predictions.npz"
    if not reference.is_file():
        fail(f"ERA5 rebuild SimVP reference file missing: {reference}")
    with np.load(reference, allow_pickle=False) as archive:
        for key in ("land_mask", "latitude"):
            if key not in archive.files:
                fail(f"ERA5 rebuild output is missing {key}: {reference}")
        mask = np.asarray(archive["land_mask"]).squeeze() == 1
        latitudes = np.asarray(archive["latitude"], dtype=np.float64).squeeze()
    if mask.shape != (90, 180) or latitudes.shape != (90,):
        fail(f"Invalid reference mask/latitude shapes: {mask.shape} / {latitudes.shape}")
    if not np.allclose(latitudes, np.linspace(89.0, -89.0, 90), atol=1e-4):
        fail("ERA5 rebuild latitude must use the 2-degree grid from 89N to 89S.")
    if not mask.any():
        fail("The land mask contains no land cells.")
    if not PROJECT_MASK_PATH.is_file():
        fail(f"Original CMIP6 prediction mask missing: {PROJECT_MASK_PATH}")
    with np.load(PROJECT_MASK_PATH, allow_pickle=False) as archive:
        key = "data" if "data" in archive.files else archive.files[0]
        original = np.asarray(archive[key]).squeeze()
    if original.shape == (180, 90):
        original = original.T
    if original.shape != mask.shape or not np.array_equal(original == 1, mask):
        fail("ERA5 rebuild and CMIP6 masks differ. Verify land/ocean orientation.")
    return mask, latitudes


def discover_models(dl_model: str) -> list[str]:
    root = HIST_ROOT / dl_model
    if not root.is_dir():
        fail(f"Historical result directory missing: {root}")
    suffix = "_-12-12"
    names = sorted(p.name[:-len(suffix)] for p in root.iterdir()
                   if p.is_dir() and p.name.endswith(suffix))
    if len(names) != EXPECTED_CMIP6_COUNT or len(set(names)) != len(names):
        fail(f"{dl_model}: expected {EXPECTED_CMIP6_COUNT} historical models, found {len(names)}: {names}")
    for name in names:
        hist = root / f"{name}{suffix}" / f"{name}_predictions.npz"
        if not hist.is_file():
            fail(f"Historical prediction file missing: {hist}")
        for scenario in SCENARIOS:
            future = FUTURE_ROOT / dl_model / name / f"{name}_{scenario}_predictions.npz"
            if not future.is_file():
                fail(f"Future prediction file missing: {future}")
    return names


def prediction_path(dl_model: str, period: str, cmip6_model: str = "") -> Path:
    if period == "era5_rebuild":
        return ERA5_ROOT / dl_model / "era5_predictions.npz"
    if period == "historical":
        return HIST_ROOT / dl_model / f"{cmip6_model}_-12-12" / f"{cmip6_model}_predictions.npz"
    return FUTURE_ROOT / dl_model / cmip6_model / f"{cmip6_model}_{period}_predictions.npz"


def area_mean(field: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    valid = mask & np.isfinite(field) & (weights > 0)
    count = int(valid.sum())
    if not count:
        return float("nan"), 0
    return float(np.sum(field[valid] * weights[valid]) / np.sum(weights[valid])), count


def score_one_lead(pred: np.ndarray, target: np.ndarray, mask: np.ndarray,
                   weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Use the same formulas as metrics.score_lead."""
    p = np.asarray(pred[:, mask], dtype=np.float64)
    y = np.asarray(target[:, mask], dtype=np.float64)
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        fail("Land predictions or targets contain NaN or Inf. Verify source data.")
    dp, dy = p - p.mean(axis=0), y - y.mean(axis=0)
    vp = np.sum(dp * dp, axis=0)
    vy = np.sum(dy * dy, axis=0)
    sse = np.sum((p - y) ** 2, axis=0)
    r = np.full(vy.shape, np.nan, dtype=np.float64)
    nse = np.full(vy.shape, np.nan, dtype=np.float64)
    nse_ok = vy > 1e-10
    r_ok = nse_ok & (vp > 1e-10)
    nse[nse_ok] = 1.0 - sse[nse_ok] / vy[nse_ok]
    r[r_ok] = np.sum(dp * dy, axis=0)[r_ok] / np.sqrt(vp[r_ok] * vy[r_ok])
    r_map = np.full(mask.shape, np.nan, dtype=np.float32)
    nse_map = np.full(mask.shape, np.nan, dtype=np.float32)
    r_map[mask], nse_map[mask] = r, nse
    r_mean, r_count = area_mean(r_map.astype(np.float64), weights, mask)
    nse_mean, nse_count = area_mean(nse_map.astype(np.float64), weights, mask)
    return r_map, nse_map, {
        "r_grid_area_mean": r_mean,
        "nse_grid_area_mean": nse_mean,
        "r_valid_land_grids": r_count,
        "nse_valid_land_grids": nse_count,
    }


def evaluate_file(path: Path, dl_model: str, period: str, cmip6_model: str,
                  mask: np.ndarray, latitudes: np.ndarray,
                  weights: np.ndarray) -> tuple[list[dict], np.ndarray, np.ndarray]:
    if not path.is_file():
        fail(f"Prediction file not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        for key in ("preds", "targets"):
            if key not in archive.files:
                fail(f"{path} is missing {key}.")
        preds = archive["preds"]
        targets = archive["targets"]
        if preds.shape != INPUT_SHAPE or targets.shape != INPUT_SHAPE:
            fail(f"{path} shape mismatch: preds={preds.shape}, targets={targets.shape}. Expected {INPUT_SHAPE}.")
        stored_r = np.asarray(archive["correlation"]).ravel() if "correlation" in archive.files else None
        if stored_r is not None and stored_r.shape != (12,):
            fail(f"{path}: correlation must contain twelve values, found {stored_r.shape}.")
        if period == "era5_rebuild":
            if "land_mask" not in archive.files or not np.array_equal(archive["land_mask"] == 1, mask):
                fail(f"{path}: embedded land mask differs from the evaluation reference.")
            if "latitude" not in archive.files or not np.allclose(archive["latitude"], latitudes):
                fail(f"{path}: embedded latitude differs from the evaluation reference.")
            if "metadata_json" not in archive.files:
                fail(f"{path}: rebuild provenance metadata missing.")
            metadata = json.loads(str(archive["metadata_json"].item()))
            if metadata.get("experiment_id") != "era5_absolute_1940_2014_rebuild":
                fail(f"{path} does not contain outputs from the current ERA5 rebuild.")
            if "target_months" not in archive.files or archive["target_months"].shape != (337, 12):
                fail(f"{path}: complete target-month records are missing.")
            months = archive["target_months"]
            if str(months[0, 0]) != "1986-01" or str(months[-1, -1]) != "2014-12":
                fail(f"{path}: target-month boundaries differ: {months[0,0]} / {months[-1,-1]}.")
        rows, r_maps, nse_maps = [], [], []
        for lead_index in range(12):
            r_map, nse_map, values = score_one_lead(
                preds[:, lead_index, 0], targets[:, lead_index, 0], mask, weights)
            old = float(stored_r[lead_index]) if stored_r is not None else float("nan")
            row = {
                "dl_model": dl_model, "period": period, "cmip6_model": cmip6_model,
                "lead": lead_index + 1, "samples": preds.shape[0], **values,
                "original_npz_correlation": old,
                "r_minus_original": values["r_grid_area_mean"] - old,
                "input_file": str(path),
            }
            if period == "era5_rebuild":
                if not np.isclose(values["r_grid_area_mean"], old, rtol=0, atol=2e-5, equal_nan=True):
                    fail(f"{path} lead={lead_index+1}: recomputed and saved correlations differ: {values['r_grid_area_mean']} / {old}.")
                for field in ("nse_grid_area_mean", "correlation_grid_area_mean"):
                    if field not in archive.files:
                        fail(f"{path}: ERA5 rebuild validation field {field} missing.")
                    expected = float(archive[field][lead_index])
                    actual = values["nse_grid_area_mean"] if field.startswith("nse") else values["r_grid_area_mean"]
                    if not np.isclose(actual, expected, rtol=0, atol=2e-5, equal_nan=True):
                        fail(f"{path} lead={lead_index+1}: validation failed for {field}: {actual} / {expected}.")
            rows.append(row)
            r_maps.append(r_map)
            nse_maps.append(nse_map)
        del preds, targets
    return rows, np.stack(r_maps), np.stack(nse_maps)


def map_ensemble(maps: list[np.ndarray], metric: str) -> np.ndarray:
    stack = np.stack(maps).astype(np.float64)
    valid = np.isfinite(stack)
    count = valid.sum(axis=0)
    if metric == "r":
        stack = np.arctanh(np.clip(stack, -0.999999, 0.999999))
    total = np.sum(np.where(valid, stack, 0.0), axis=0)
    mean = np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)
    return (np.tanh(mean) if metric == "r" else mean).astype(np.float32)


def mean_sd(values: list[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not a.size:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else float("nan")


def summarize(dl_model: str, period: str, members: list[tuple[list[dict], np.ndarray, np.ndarray]],
              mask: np.ndarray, weights: np.ndarray) -> list[dict]:
    summaries = []
    for index in range(12):
        r_map = map_ensemble([item[1][index] for item in members], "r")
        nse_map = map_ensemble([item[2][index] for item in members], "nse")
        ensemble_r, r_count = area_mean(r_map.astype(np.float64), weights, mask)
        ensemble_nse, nse_count = area_mean(nse_map.astype(np.float64), weights, mask)
        r_member_mean, r_member_sd = mean_sd([item[0][index]["r_grid_area_mean"] for item in members])
        nse_member_mean, nse_member_sd = mean_sd([item[0][index]["nse_grid_area_mean"] for item in members])
        summaries.append({
            "dl_model": dl_model, "period": period, "lead": index + 1,
            "cmip6_model_count": 0 if period == "era5_rebuild" else len(members),
            "r_ensemble_map_area_mean": ensemble_r,
            "nse_ensemble_map_area_mean": ensemble_nse,
            "r_member_area_mean_mean": r_member_mean,
            "r_member_area_mean_sd": r_member_sd,
            "nse_member_area_mean_mean": nse_member_mean,
            "nse_member_area_mean_sd": nse_member_sd,
            "r_valid_land_grids": r_count,
            "nse_valid_land_grids": nse_count,
            "ensemble_r_method": "Fisher-z per grid, then cos(lat) area mean" if len(members) > 1 else "single grid temporal r then cos(lat) area mean",
        })
    return summaries


def write_csv(path: Path, rows: list[dict], columns: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def draw_curves(summary_rows: list[dict], dl_model: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), constrained_layout=True)
    for period in PERIOD_ORDER:
        sub = sorted((row for row in summary_rows if row["period"] == period), key=lambda row: row["lead"])
        if not sub:
            continue
        months = [row["lead"] for row in sub]
        style = {"color": COLORS[period], "lw": 2.2, "marker": "o", "ms": 3.3}
        axes[0].plot(months, [row["r_ensemble_map_area_mean"] for row in sub], label=PERIOD_LABELS[period], **style)
        axes[1].plot(months, [row["nse_ensemble_map_area_mean"] for row in sub], label=PERIOD_LABELS[period], **style)
    for ax, label in zip(axes, ("Area mean of grid temporal r", "Area mean of grid temporal NSE")):
        ax.set(xlabel="Lead (months)", ylabel=label, xticks=range(1, 13))
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.grid(alpha=0.17)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(-1, 1)
    axes[0].legend(loc="best", fontsize=8, frameon=False)
    fig.suptitle(f"{dl_model}: unified absolute-prediction evaluation", fontsize=14, fontweight="bold")
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def draw_member_curves(member_rows: list[dict], dl_model: str, cmip6_model: str,
                       path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for period in ("historical", *SCENARIOS):
        sub = sorted((row for row in member_rows
                      if row["period"] == period and row["cmip6_model"] == cmip6_model),
                     key=lambda row: row["lead"])
        if len(sub) != 12:
            fail(f"{dl_model}/{cmip6_model}/{period}: twelve forecast leads are required.")
        for ax, field in zip(axes, ("r_grid_area_mean", "nse_grid_area_mean")):
            ax.plot(range(1, 13), [row[field] for row in sub],
                    color=COLORS[period], label=PERIOD_LABELS[period], lw=2)
    for ax, label in zip(axes, ("Grid temporal r, area mean", "Grid temporal NSE, area mean")):
        ax.set(xlabel="Lead (months)", ylabel=label, xticks=range(1, 13))
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.grid(alpha=0.17)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(-1, 1)
    axes[0].legend(loc="best", fontsize=7.5, frameon=False)
    fig.suptitle(f"{dl_model} | {cmip6_model}", fontsize=12.5, fontweight="bold")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def run() -> None:
    if not MODELS_TO_EVALUATE or any(model not in MODEL_NAMES for model in MODELS_TO_EVALUATE):
        fail(f"MODELS_TO_EVALUATE must be selected from {MODEL_NAMES}.")
    roots = (ERA5_ROOT, HIST_ROOT, FUTURE_ROOT)
    if any(OUTPUT_ROOT == root or root in OUTPUT_ROOT.parents for root in roots):
        fail("The evaluation output directory must be outside the prediction-result directories.")
    mask, latitudes = load_mask()
    weights = np.broadcast_to(np.cos(np.deg2rad(latitudes))[:, None], mask.shape)
    all_members: list[dict] = []
    all_summary: list[dict] = []
    model_lists: dict[str, list[str]] = {}
    for dl_model in MODELS_TO_EVALUATE:
        cmip6_models = discover_models(dl_model)
        model_lists[dl_model] = cmip6_models
        print(f"\n[{dl_model}] {len(cmip6_models)} CMIP6 models shared by historical and future periods: {cmip6_models}", flush=True)
        results: dict[str, list[tuple[list[dict], np.ndarray, np.ndarray]]] = defaultdict(list)
        era5_path = prediction_path(dl_model, "era5_rebuild")
        era5 = evaluate_file(era5_path, dl_model, "era5_rebuild", "", mask, latitudes, weights)
        results["era5_rebuild"].append(era5)
        all_members.extend(era5[0])
        print(f"  ERA5 rebuild: {era5_path}", flush=True)
        for period in ("historical", *SCENARIOS):
            for index, name in enumerate(cmip6_models, 1):
                path = prediction_path(dl_model, period, name)
                item = evaluate_file(path, dl_model, period, name, mask, latitudes, weights)
                results[period].append(item)
                all_members.extend(item[0])
                print(f"  {period} [{index:02d}/{len(cmip6_models):02d}] {name}: "
                      f"lead1 r={item[0][0]['r_grid_area_mean']:.4f}, "
                      f"NSE={item[0][0]['nse_grid_area_mean']:.4f}", flush=True)
        model_summary = []
        for period in PERIOD_ORDER:
            model_summary.extend(summarize(dl_model, period, results[period], mask, weights))
        all_summary.extend(model_summary)
        output = OUTPUT_ROOT / dl_model
        members_dir = output / "cmip6_member_curves"
        members_dir.mkdir(parents=True, exist_ok=True)
        draw_curves(model_summary, dl_model, output / "unified_r_nse_1to12.png")
        current_rows = [row for row in all_members if row["dl_model"] == dl_model]
        for name in cmip6_models:
            draw_member_curves(current_rows, dl_model, name, members_dir / f"{name}_historical_ssp_r_nse.png")
        del results
        gc.collect()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_ROOT / "member_metrics_by_lead.csv", all_members, MEMBER_COLUMNS)
    write_csv(OUTPUT_ROOT / "ensemble_metrics_by_lead.csv", all_summary, SUMMARY_COLUMNS)
    manifest = {
        "models": list(MODELS_TO_EVALUATE), "cmip6_models": model_lists,
        "expected_samples_per_file": EXPECTED_SAMPLES,
        "metric_definition": "per-grid temporal r/NSE -> cos(latitude) land area mean; no NSE zero clipping",
        "ensemble_r": "Fisher-z mean across CMIP6 per grid -> cos(latitude) land area mean",
        "ensemble_nse": "arithmetic mean across CMIP6 per grid -> cos(latitude) land area mean",
        "original_npz_correlation": "audit column only; never used for new curves or summaries",
        "original_files_modified": False,
    }
    (OUTPUT_ROOT / "evaluation_method.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nEvaluation tables and figures saved: {OUTPUT_ROOT}", flush=True)
    print("Source prediction arrays, checkpoints and existing figures are retained.", flush=True)


if __name__ == "__main__":
    run()
