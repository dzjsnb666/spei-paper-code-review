"""IG source maps and held-out input ablations for absolute SimVP SPEI-3.

Run from the project root or copy this entire folder into the root on the
training host. No training is performed. See README.md for pilot/full commands.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import ig_config as settings

from ig_utils import CHANNELS, GIORGI_21, IG_SAMPLING_VERSION, INTERVENTIONS, PERIODS, SELECTED_CMIP6, baseline_window, check_data, grid_skill_fields, intervene, lat_lon, monthly_climatology, region_weights, sample_indices, weighted_region_skill


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=settings.PROJECT_ROOT)
    parser.add_argument("--data-era5", type=Path, default=settings.DATA_ERA5)
    parser.add_argument("--data-historical", type=Path, default=settings.DATA_HISTORICAL)
    parser.add_argument("--data-future", type=Path, default=settings.DATA_FUTURE)
    parser.add_argument("--mask-path", type=Path, default=settings.LAND_MASK)
    parser.add_argument("--ckpt-era5-root", type=Path, default=settings.CKPT_ERA5_ROOT)
    parser.add_argument("--ckpt-historical-root", type=Path, default=settings.CKPT_HISTORICAL_ROOT)
    parser.add_argument("--ckpt-future-root", type=Path, default=settings.CKPT_FUTURE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=settings.OUTPUT_DIR)
    parser.add_argument("--periods", nargs="+", choices=PERIODS, default=list(settings.PERIODS_TO_RUN))
    parser.add_argument("--models", nargs="+", default=list(settings.CMIP6_MODELS_TO_RUN), help="CMIP6 names or 'all'; ignored for ERA5")
    parser.add_argument("--regions", nargs="+", default=list(settings.REGIONS_TO_RUN), help="Giorgi abbreviations or 'all'")
    parser.add_argument("--leads", nargs="+", type=int, default=list(settings.LEADS_TO_RUN))
    parser.add_argument("--ig-samples", type=int, default=settings.IG_SAMPLES, help="Per region/lead/model; 0 means all test windows")
    parser.add_argument("--ig-steps", type=int, default=settings.IG_STEPS)
    parser.add_argument("--ablation-samples", type=int, default=settings.ABLATION_SAMPLES, help="0 means all 337 test windows")
    parser.add_argument("--batch-size", type=int, default=settings.BATCH_SIZE)
    parser.add_argument("--interventions", nargs="+", choices=INTERVENTIONS,
                        default=list(settings.INTERVENTIONS_TO_RUN))
    parser.add_argument("--sample-mode", choices=("calendar", "drought"), default=settings.IG_SAMPLE_MODE,
                        help="IG cases only; drought means regional true SPEI <= -1")
    parser.add_argument("--target", choices=("drought", "spei"), default=settings.IG_TARGET,
                        help="IG target: negative regional SPEI (drought) or regional SPEI")
    parser.add_argument("--seed", type=int, default=settings.RANDOM_SEED)
    parser.add_argument("--only-ig", action="store_true", default=settings.ONLY_IG)
    parser.add_argument("--only-ablation", action="store_true", default=settings.ONLY_ABLATION)
    parser.add_argument("--skip-existing", action="store_true", default=settings.SKIP_EXISTING)
    parser.add_argument("--check-paths", action="store_true", default=settings.CHECK_PATHS_ONLY,
                        help="Print required files without loading model/data")
    return parser.parse_args()


def resolved_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.project_root = args.project_root.resolve()
    args.ckpt_era5_root = args.ckpt_era5_root or args.project_root / "checkpoints-absolute-era5-finetune-detrend_rebuild" / "ERA5_Finetune"
    args.ckpt_historical_root = args.ckpt_historical_root or args.project_root / "checkpoints-absolute-cmip6-historical-finetune-detrend" / "CMIP6_Finetune-12-12"
    args.ckpt_future_root = args.ckpt_future_root or args.project_root / "checkpoints-absolute-cmip6-ssp-finetune-detrend" / "CMIP6_SSP_Finetune-12-12"
    if args.mask_path is None:
        primary = args.project_root / "era5_processed_dataset" / "land_sea_mask.npz"
        fallback = args.data_era5 / "land_sea_mask.npz"
        args.mask_path = primary if primary.exists() else fallback
    args.output_dir = args.output_dir.resolve()
    if args.models == ["all"]:
        args.models = list(SELECTED_CMIP6)
    unknown = set(args.models) - set(SELECTED_CMIP6)
    if unknown:
        raise ValueError(f"Models outside the manuscript's selected ten: {sorted(unknown)}")
    if not args.models or any(not 1 <= lead <= 12 for lead in args.leads):
        raise ValueError("Select at least one CMIP6 model and leads within 1..12")
    if args.only_ig and args.only_ablation:
        raise ValueError("--only-ig and --only-ablation cannot be combined")
    if args.ig_steps < 2 or args.batch_size < 1:
        raise ValueError("--ig-steps must be >=2 and --batch-size >=1")
    return args


def checkpoint(args: argparse.Namespace, period: str, model_name: str) -> Path:
    if period == "era5":
        return args.ckpt_era5_root / "SimVP" / "SimVP_era5_ft_best.ckpt"
    if period == "historical":
        directory = args.ckpt_historical_root / "SimVP_12-12" / model_name
        options = (directory / "SimVP_ft_best.ckpt",
                   directory / f"SimVP_ft_{model_name}_best.ckpt")
        return next((path for path in options if path.exists()), options[0])
    return args.ckpt_future_root / "SimVP" / f"{model_name}_{period}" / "SimVP_ssp_best.ckpt"


def data_paths(args: argparse.Namespace, period: str, model_name: str) -> list[Path]:
    if period == "era5":
        return [args.data_era5 / "train_data.npz", args.data_era5 / "test_data.npz"]
    if period == "historical":
        return [args.data_historical / f"CMIP6_{model_name}_finetune.npz"]
    return [args.data_future / f"CMIP6_{model_name}_{period}_75yr.npz"]


def requirements(args: argparse.Namespace) -> list[tuple[str, str, list[Path]]]:
    jobs = []
    for period in args.periods:
        for model in (["ERA5"] if period == "era5" else args.models):
            jobs.append((period, model, data_paths(args, period, model) + [checkpoint(args, period, model)]))
    return jobs


def print_requirements(args: argparse.Namespace) -> bool:
    missing = []
    paths = [("land mask", args.mask_path)]
    for period, model, files in requirements(args):
        paths.extend((f"{period}/{model}", path) for path in files)
    for label, path in paths:
        found = path.is_file()
        print(f"{'OK     ' if found else 'MISSING'} {label}: {path}")
        if not found:
            missing.append(str(path))
    return not missing


def load_npz_data(path: Path) -> np.ndarray:
    with np.load(path) as archive:
        if "data" not in archive:
            raise KeyError(f"{path} has no 'data' array")
        data = np.asarray(archive["data"])
    return check_data(data, str(path))


def load_train_test(args: argparse.Namespace, period: str, model_name: str):
    paths = data_paths(args, period, model_name)
    if period == "era5":
        train, test = (load_npz_data(path) for path in paths)
        first_train_month = 3  # ERA5 converter removes Jan-Feb 1940.
    else:
        data = load_npz_data(paths[0])
        if data.shape[0] != 900:
            raise ValueError(f"{paths[0]}: expected 900 months (75 years), got {data.shape[0]}")
        train, test = data[:360].copy(), data[540:].copy()
        first_train_month = 1
        del data
    if test.shape[0] != 360:
        raise ValueError(f"{period}/{model_name}: test must be Jan 1985/2070 through Dec 2014/2099 (360 months), got {test.shape[0]}")
    clim, support = monthly_climatology(train, first_train_month)
    return test, clim, support


def load_land_and_regions(args: argparse.Namespace):
    import regionmask
    with np.load(args.mask_path) as archive:
        mask = np.asarray(archive["data"])
    land = np.squeeze(mask) == 1
    if land.shape != (90, 180):
        raise ValueError(f"land mask must be [90,180], got {land.shape}")
    lat, lon = lat_lon()
    regions = regionmask.defined_regions.giorgi
    region_mask = np.asarray(regions.mask(lon, lat))
    abbrevs = {str(a).upper(): int(n) for n, a in zip(regions.numbers, regions.abbrevs)}
    names = list(GIORGI_21) if args.regions == ["all"] else [x.upper() for x in args.regions]
    for name in names:
        if name not in abbrevs:
            raise ValueError(f"Unknown Giorgi region {name}; choices: {list(abbrevs)}")
    weights = {name: region_weights(abbrevs[name], region_mask, land) for name in names}
    return weights


def load_model(args: argparse.Namespace, ckpt: Path, device):
    import torch
    if str(args.project_root) not in sys.path:
        sys.path.insert(0, str(args.project_root))
    from models.simvp_model import SimVP_Model
    model_args = SimpleNamespace(
        input_step=12, predict_step=12, surface_channels=5,
        surface_lat=90, surface_lon=180, spei_output_clip=None,
    )
    model = SimVP_Model(model_args)
    try:
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    except TypeError:  # Older training environment.
        saved = torch.load(ckpt, map_location="cpu")
    if saved.get("prediction_mode") not in (None, "absolute"):
        raise ValueError(f"Not an absolute checkpoint: {ckpt}")
    if saved.get("model_name") not in (None, "SimVP"):
        raise ValueError(f"Not a SimVP checkpoint: {ckpt}")
    state = {k.removeprefix("module.").removeprefix("_orig_mod."): v
             for k, v in saved["net_param"].items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def scalar_target(prediction, lead: int, weights, sign: float):
    return sign * (prediction[:, lead - 1, 0] * weights).sum()


def integrated_gradients(model, x: np.ndarray, baseline: np.ndarray,
                         lead: int, weights: np.ndarray, sign: float,
                         steps: int, device):
    import torch
    x_t = torch.from_numpy(x[None]).to(device)
    b_t = torch.from_numpy(baseline[None]).to(device)
    delta = x_t - b_t
    w_t = torch.from_numpy(weights).to(device)
    total_grad = torch.zeros_like(x_t)
    # Midpoint integration avoids the gradient at either endpoint.
    for step in range(steps):
        alpha = (step + 0.5) / steps
        z = (b_t + alpha * delta).detach().requires_grad_(True)
        value = scalar_target(model(z), lead, w_t, sign)
        gradient = torch.autograd.grad(value, z, retain_graph=False)[0]
        total_grad += gradient.detach()
        del z, value, gradient
    attribution = (delta * total_grad / steps).detach()
    with torch.no_grad():
        output_x = scalar_target(model(x_t), lead, w_t, sign).item()
        output_b = scalar_target(model(b_t), lead, w_t, sign).item()
    gap = output_x - output_b
    error = abs(float(attribution.sum().item()) - gap)
    relative = error / max(abs(gap), 0.1)
    return attribution[0].cpu().numpy(), output_x, output_b, error, relative


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run_ig(args, period: str, model_name: str, model, test, clim, support,
           regions: dict[str, np.ndarray], device):
    n_windows = test.shape[0] - 23
    target_sign = -1.0 if args.target == "drought" else 1.0
    for region, weights in regions.items():
        for lead in args.leads:
            directory = args.output_dir / "individual" / period / model_name / "ig"
            directory.mkdir(parents=True, exist_ok=True)
            stem = f"{region}_lead{lead}_{args.sample_mode}_{args.target}"
            npz_path = directory / f"{stem}.npz"
            eligible = None
            if args.sample_mode == "drought":
                true_mean = np.asarray([
                    float((test[i + 12 + lead - 1, 0] * weights).sum())
                    for i in range(n_windows)
                ])
                eligible = true_mean <= -1.0
            ids = sample_indices(n_windows, lead, args.ig_samples, args.seed,
                                 eligible=eligible)
            if not ids.size:
                print(f"No eligible windows for IG {period}/{model_name}/{region}/lead{lead}")
                continue
            if args.skip_existing and npz_path.is_file():
                with np.load(npz_path) as old:
                    current = ("ig_steps" in old and "seed" in old and "sampling_version" in old
                               and int(old["ig_steps"]) == args.ig_steps
                               and int(old["seed"]) == args.seed
                               and int(old["sampling_version"]) == IG_SAMPLING_VERSION
                               and np.array_equal(old["sample_indices"], ids))
                if current:
                    print(f"SKIP IG {npz_path}")
                    continue
            map_abs = np.zeros((5, 90, 180), dtype=np.float64)
            map_signed = np.zeros_like(map_abs)
            lag_abs = np.zeros((12, 5), dtype=np.float64)
            case_rows = []
            support_12 = support[None]
            for number, index in enumerate(ids, 1):
                x = test[index:index + 12].copy()
                baseline = baseline_window(clim, int(index))
                baseline = np.where(support_12, baseline, x).astype(np.float32)
                attr, out_x, out_b, abs_error, rel_error = integrated_gradients(
                    model, x, baseline, lead, weights, target_sign,
                    args.ig_steps, device,
                )
                attr *= support_12
                abs_attr = np.abs(attr)
                map_abs += abs_attr.sum(axis=0)
                # Calendar-balanced samples include wet and dry months, whose signed values may cancel.
                # Use abs_map for the figures and retain signed_map for event-specific analyses.
                map_signed += attr.sum(axis=0)
                lag_abs += abs_attr.sum(axis=(2, 3))
                case_rows.append({
                    "period": period, "model": model_name, "region": region,
                    "lead": lead, "window_index": int(index),
                    "target_spei": float((test[index + 12 + lead - 1, 0] * weights).sum()),
                    "model_target": out_x, "baseline_target": out_b,
                    "completeness_abs_error": abs_error,
                    "completeness_rel_error": rel_error,
                    "ig_steps": args.ig_steps,
                })
                print(f"IG {period}/{model_name}/{region}/lead{lead}: {number}/{len(ids)} ", end="\r", flush=True)
            print()
            n = len(ids)
            source_cells = support.sum(axis=(1, 2))
            channel_mass = map_abs.sum(axis=(1, 2)) / n
            np.savez_compressed(
                npz_path,
                abs_map=(map_abs / n).astype(np.float32),
                signed_map=(map_signed / n).astype(np.float32),
                lag_abs=(lag_abs / n).astype(np.float32),
                channel_mass=channel_mass.astype(np.float32),
                channel_share=(channel_mass / max(channel_mass.sum(), 1e-12)).astype(np.float32),
                channel_mean_per_valid=(channel_mass / np.maximum(source_cells * 12, 1)).astype(np.float32),
                support=support.astype(np.uint8),
                sample_indices=ids,
                n_samples=np.asarray(n, dtype=np.int32),
                ig_steps=np.asarray(args.ig_steps, dtype=np.int32),
                seed=np.asarray(args.seed, dtype=np.int32),
                sampling_version=np.asarray(IG_SAMPLING_VERSION, dtype=np.int32),
                region=np.asarray(region), lead=np.asarray(lead),
                period=np.asarray(period), model=np.asarray(model_name),
                target=np.asarray(args.target), sample_mode=np.asarray(args.sample_mode),
            )
            write_csv(directory / f"{stem}_cases.csv", case_rows)
            bad = sum(row["completeness_rel_error"] > 0.05 for row in case_rows)
            print(f"Saved {npz_path}; completeness >5%: {bad}/{n}. If high, rerun with --ig-steps 64")


def predict_windows(model, test: np.ndarray, clim: np.ndarray,
                    support: np.ndarray, indices: np.ndarray,
                    leads: list[int], batch_size: int, device,
                    intervention: str | None = None) -> np.ndarray:
    import torch
    predictions = np.empty((len(indices), len(leads), 90, 180), dtype=np.float32)
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start + batch_size]
        inputs = np.stack([test[i:i + 12] for i in ids]).astype(np.float32)
        if intervention is not None:
            baselines = np.stack([baseline_window(clim, int(i)) for i in ids])
            inputs = intervene(inputs, baselines, intervention, support)
        with torch.no_grad():
            output = model(torch.from_numpy(inputs).to(device))
            predictions[start:start + len(ids)] = output[:, np.asarray(leads) - 1, 0].cpu().numpy()
    return predictions


def run_ablation(args, period: str, model_name: str, model, test, clim, support,
                 regions: dict[str, np.ndarray], device):
    directory = args.output_dir / "individual" / period / model_name
    csv_path = directory / "ablation_skill.csv"
    n_windows = test.shape[0] - 23
    indices = sample_indices(n_windows, 1, args.ablation_samples, args.seed)
    if len(indices) < 3:
        raise ValueError("Ablation needs at least three test windows")
    if args.skip_existing and csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8-sig") as stream:
            old_rows = list(csv.DictReader(stream))
        expected = {(region, str(lead), intervention)
                    for region in regions for lead in args.leads
                    for intervention in args.interventions}
        observed = {(row.get("region"), row.get("lead"), row.get("intervention"))
                    for row in old_rows}
        current = (observed == expected and len(old_rows) == len(expected)
                   and all(int(row.get("n_test_windows", -1)) == len(indices)
                           and int(row.get("seed", -1)) == args.seed for row in old_rows))
        if current:
            print(f"SKIP ablation {csv_path}")
            return
    targets = np.stack([
        np.stack([test[i + 12 + lead - 1, 0] for lead in args.leads])
        for i in indices
    ]).astype(np.float32)
    print(f"Ablation {period}/{model_name}: {len(indices)}/{n_windows} test windows")
    full = predict_windows(model, test, clim, support, indices, args.leads,
                           args.batch_size, device)
    full_fields = [grid_skill_fields(full[:, j], targets[:, j])
                   for j in range(len(args.leads))]
    full_skill = {
        (region, lead): weighted_region_skill(full_fields[j], weights)
        for region, weights in regions.items()
        for j, lead in enumerate(args.leads)
    }
    rows = []
    for intervention in args.interventions:
        ablated = predict_windows(model, test, clim, support, indices, args.leads,
                                  args.batch_size, device, intervention)
        ablated_fields = [grid_skill_fields(ablated[:, j], targets[:, j])
                          for j in range(len(args.leads))]
        for region, weights in regions.items():
            for j, lead in enumerate(args.leads):
                base = full_skill[region, lead]
                changed = weighted_region_skill(ablated_fields[j], weights)
                rows.append({
                    "period": period, "model": model_name, "region": region,
                    "lead": lead, "intervention": intervention,
                    "n_test_windows": len(indices), "n_total_test_windows": n_windows,
                    "seed": args.seed,
                    "n_valid_grids": base.n_valid,
                    "full_nse": base.nse, "ablated_nse": changed.nse,
                    "nse_drop": base.nse - changed.nse,
                    "full_r": base.pearson_r, "ablated_r": changed.pearson_r,
                    "r_drop": base.pearson_r - changed.pearson_r,
                })
        print(f"  {intervention} completed")
    write_csv(csv_path, rows)
    print(f"Saved {csv_path}")


def main():
    args = resolved_paths(parse_args())
    ok = print_requirements(args)
    if args.check_paths:
        return 0 if ok else 1
    if not ok:
        raise FileNotFoundError("Some required data/checkpoint files are missing. Override paths with CLI flags.")
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: no GPU detected; IG on the full SimVP may be very slow.")
    regions = load_land_and_regions(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump({key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()}, stream, indent=2, ensure_ascii=False)
    for period, model_name, _ in requirements(args):
        print(f"\n=== {period}/{model_name} on {device} ===")
        test, clim, support = load_train_test(args, period, model_name)
        model = load_model(args, checkpoint(args, period, model_name), device)
        if not args.only_ablation:
            run_ig(args, period, model_name, model, test, clim, support, regions, device)
        if not args.only_ig:
            run_ablation(args, period, model_name, model, test, clim, support, regions, device)
        del model, test, clim, support
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

