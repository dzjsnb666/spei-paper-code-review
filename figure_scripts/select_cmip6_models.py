# -*- coding: utf-8 -*-
"""Select ten of sixteen CMIP6 models for each DL model using spatial NSE agreement with ERA5.

At each lead, compute ERA5 and CMIP6 grid-cell NSE and their spatial Pearson correlation
over common valid land cells using cosine-latitude weights. Rank models by the
arithmetic mean of twelve lead-wise correlations. Indices are one-based after sorting names.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ERA5_ROOT = PROJECT_ROOT / "results-absolute-era5-finetune-detrend_rebuild"
CMIP6_ROOT = (
    PROJECT_ROOT / "results-absolute-cmip6-historical-finetune-detrend"
    / "CMIP6_Finetune-12-12"
)
MASK_PATH = PROJECT_ROOT / "era5_processed_dataset" / "land_sea_mask.npz"
OUTPUT_CSV = Path(__file__).resolve().parent / "cmip6_era5_nse_spatial_consistency.csv"

DL_MODELS = ("ConvLSTM", "PredRNN", "SimVP", "SwinLSTM", "SwinST_7var315")
LEADS = range(12)
EXPECTED_CMIP6_MODELS = 16
EXCLUDE_COUNT = 6


def prediction_arrays(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as archive:
        missing = {"preds", "targets"} - set(archive.files)
        if missing:
            raise KeyError(f"{path} is missing {sorted(missing)}.")
        preds = np.asarray(archive["preds"])
        targets = np.asarray(archive["targets"])
    if preds.ndim != 5 or targets.ndim != 5:
        raise ValueError(f"{path}: expected shape [sample, lead, channel, lat, lon].")
    if preds.shape[0] != targets.shape[0] or preds.shape[1] < 12 or targets.shape[1] < 12:
        raise ValueError(f"{path}: sample counts differ or fewer than twelve leads are available.")
    if preds.shape[-2:] != (90, 180) or targets.shape[-2:] != (90, 180):
        raise ValueError(f"{path}: expected spatial shape (90, 180).")
    return preds, targets


def nse_map(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    valid = np.isfinite(pred) & np.isfinite(target)
    count = valid.sum(axis=0)
    obs = np.where(valid, target, np.nan)
    mean = np.nanmean(obs, axis=0)
    numerator = np.nansum(np.where(valid, (target - pred) ** 2, 0.0), axis=0)
    denominator = np.nansum((obs - mean) ** 2, axis=0)
    result = np.full(target.shape[1:], np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=result,
              where=(count >= 2) & (denominator > 1e-12))
    return (1.0 - result).astype(np.float32)


def nse_maps(path: Path) -> list[np.ndarray]:
    preds, targets = prediction_arrays(path)
    maps = [nse_map(preds[:, lead, 0], targets[:, lead, 0]) for lead in LEADS]
    del preds, targets
    return maps


def spatial_correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3:
        return float("nan")
    weights = np.broadcast_to(np.cos(np.deg2rad(np.linspace(89, -89, 90)))[:, None], a.shape)[valid]
    x = a[valid].astype(np.float64)
    y = b[valid].astype(np.float64)
    x -= np.average(x, weights=weights)
    y -= np.average(y, weights=weights)
    denominator = np.sqrt(np.sum(weights * x * x) * np.sum(weights * y * y))
    return float(np.sum(weights * x * y) / denominator) if denominator > 1e-12 else float("nan")


def era5_file(dl_model: str) -> Path:
    candidates = (
        ERA5_ROOT / "ERA5_Finetune" / dl_model / "era5_predictions.npz",
        ERA5_ROOT / dl_model / "era5_predictions.npz",
    )
    return next((path for path in candidates if path.is_file()), candidates[0])


def cmip6_files(dl_model: str) -> list[tuple[str, Path]]:
    root = CMIP6_ROOT / dl_model
    found = []
    for directory in root.iterdir():
        if directory.is_dir() and directory.name.endswith("_-12-12"):
            name = directory.name.removesuffix("_-12-12")
            path = directory / f"{name}_predictions.npz"
            if path.is_file():
                found.append((name, path))
    found.sort(key=lambda item: item[0].lower())
    if len(found) != EXPECTED_CMIP6_MODELS:
        raise RuntimeError(f"{dl_model}: expected {EXPECTED_CMIP6_MODELS} CMIP6 results, found {len(found)}.")
    return found


def main() -> None:
    with np.load(MASK_PATH) as archive:
        mask = np.asarray(archive["data"]).squeeze()
    if mask.shape != (90, 180):
        raise ValueError(f"Land mask must have shape (90, 180), found {mask.shape}.")
    mask = mask == 1

    rows = []
    for dl_model in DL_MODELS:
        print(f"\n{dl_model}: computing spatial NSE agreement for twelve leads.")
        reference = nse_maps(era5_file(dl_model))
        scores = []
        for position, (name, path) in enumerate(cmip6_files(dl_model), 1):
            member = nse_maps(path)
            monthly = [spatial_correlation(reference[i], member[i], mask) for i in LEADS]
            score = float(np.mean(monthly)) if np.all(np.isfinite(monthly)) else float("nan")
            scores.append((position, name, score, monthly))
        if any(not np.isfinite(score) for _, _, score, _ in scores):
            raise RuntimeError(f"{dl_model}: invalid lead-wise scores prevent reliable ranking. Check NPZ files and the land mask.")

        excluded = {position for position, _, _, _ in sorted(scores, key=lambda x: (x[2], x[1]))[:EXCLUDE_COUNT]}
        print("Excluded indices (one-based):", sorted(excluded))
        print("Excluded models:", [name for position, name, _, _ in scores if position in excluded])
        for position, name, score, monthly in scores:
            print(f"  {position:2d}. {name:<28} mean r={score:+.4f}  {'excluded' if position in excluded else 'retained'}")
            rows.append([dl_model, position, name, *monthly, score, position in excluded])

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dl_model", "position_1based", "cmip6_model",
                         *[f"lead_{lead + 1}_spatial_r" for lead in LEADS],
                         "mean_12_leads_spatial_r", "exclude"])
        writer.writerows(rows)
    print(f"\nDetailed results saved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
