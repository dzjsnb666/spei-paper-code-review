"""Equal-model summaries of IG and paired ablation results.

Run after the individual jobs finish. The ten selected CMIP6 models each
receive one vote; test windows and grid cells are never treated as models.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import ig_config as settings

from ig_utils import CHANNELS, GIORGI_21, IG_SAMPLING_VERSION, SELECTED_CMIP6


def args_parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=settings.OUTPUT_DIR)
    p.add_argument("--require-ten", action="store_true", default=settings.REQUIRE_TEN_MODELS,
                   help="Fail unless each CMIP6 group contains all ten selected models")
    return p.parse_args()


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")


def summarize_ig(root: Path, require_ten: bool):
    grouped = defaultdict(dict)
    legacy_count = 0
    for path in (root / "individual").glob("*/*/ig/*.npz"):
        with np.load(path) as data:
            if "sampling_version" not in data or int(data["sampling_version"]) < IG_SAMPLING_VERSION:
                legacy_count += 1
            period, model = str(data["period"]), str(data["model"])
            region, lead = str(data["region"]), int(data["lead"])
            target, sample_mode = str(data["target"]), str(data["sample_mode"])
            key = (period, region, lead, target, sample_mode)
            grouped[key][model] = {
                "abs_map": data["abs_map"].astype(np.float64),
                "signed_map": data["signed_map"].astype(np.float64),
                "lag_abs": data["lag_abs"].astype(np.float64),
                "channel_mass": data["channel_mass"].astype(np.float64),
                "n_samples": int(data["n_samples"]),
            }
    if legacy_count:
        print(f"WARNING: {legacy_count} IG files use legacy sampling that omitted months 9-12 when eight cases were selected. Rerun IG before using these outputs.")
    rows = []
    dest = root / "summary" / "ig"
    dest.mkdir(parents=True, exist_ok=True)
    for (period, region, lead, target, sample_mode), models in sorted(grouped.items()):
        if require_ten and period != "era5" and set(models) != set(SELECTED_CMIP6):
            raise ValueError(f"IG {period}/{region}/lead{lead}: found {len(models)} models, need ten")
        if period != "era5" and len(models) < 10:
            print(f"WARNING IG {period}/{region}/lead{lead}: {len(models)}/10 models")
        abs_map = np.mean([item["abs_map"] for item in models.values()], axis=0)
        signed_map = np.mean([item["signed_map"] for item in models.values()], axis=0)
        lag_abs = np.mean([item["lag_abs"] for item in models.values()], axis=0)
        masses = np.stack([item["channel_mass"] for item in models.values()])
        shares = masses / np.maximum(masses.sum(axis=1, keepdims=True), 1e-12)
        channel_share = shares.mean(axis=0)
        name = f"{period}_{region}_lead{lead}_{sample_mode}_{target}"
        np.savez_compressed(dest / f"{name}.npz", abs_map=abs_map.astype(np.float32),
                            signed_map=signed_map.astype(np.float32),
                            lag_abs=lag_abs.astype(np.float32),
                            channel_share=channel_share.astype(np.float32),
                            model_names=np.asarray(sorted(models)),
                            n_models=np.asarray(len(models)))
        for ch, share in zip(CHANNELS, channel_share):
            rows.append({"period": period, "region": region, "lead": lead,
                         "target": target, "sample_mode": sample_mode,
                         "channel": ch, "mean_ig_share": float(share),
                         "n_models": len(models),
                         "models": ";".join(sorted(models)),
                         "min_samples_per_model": min(x["n_samples"] for x in models.values())})
    write_csv(root / "summary" / "ig_channel_share.csv", rows)
    return len(grouped)


def summarize_ablation(root: Path, require_ten: bool):
    groups = defaultdict(dict)
    for path in (root / "individual").glob("*/*/ablation_skill.csv"):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                key = (row["period"], row["region"], int(row["lead"]), row["intervention"])
                groups[key][row["model"]] = row
    result = []
    for (period, region, lead, intervention), models in sorted(groups.items()):
        if require_ten and period != "era5" and set(models) != set(SELECTED_CMIP6):
            raise ValueError(f"Ablation {period}/{region}/lead{lead}/{intervention}: {len(models)}/10 models")
        if period != "era5" and len(models) < 10:
            print(f"WARNING ablation {period}/{region}/lead{lead}/{intervention}: {len(models)}/10 models")
        nse, nse_sd = mean_sd([float(row["nse_drop"]) for row in models.values()])
        r, r_sd = mean_sd([float(row["r_drop"]) for row in models.values()])
        full_nse, _ = mean_sd([float(row["full_nse"]) for row in models.values()])
        full_r, _ = mean_sd([float(row["full_r"]) for row in models.values()])
        result.append({"period": period, "region": region, "lead": lead,
                       "intervention": intervention, "n_models": len(models),
                       "models": ";".join(sorted(models)),
                       "mean_full_nse": full_nse, "mean_full_r": full_r,
                       "mean_nse_drop": nse, "sd_nse_drop_models": nse_sd,
                       "mean_r_drop": r, "sd_r_drop_models": r_sd,
                       "min_test_windows": min(int(row["n_test_windows"]) for row in models.values())})
    write_csv(root / "summary" / "ablation_equal_model_means.csv", result)

    paired = []
    for (period, region, lead, intervention), future in sorted(groups.items()):
        if not period.startswith("ssp"):
            continue
        historical = groups.get(("historical", region, lead, intervention), {})
        matched = sorted(set(future) & set(historical))
        if not matched:
            continue
        if require_ten and set(matched) != set(SELECTED_CMIP6):
            raise ValueError(f"Paired {period}/{region}/lead{lead}/{intervention}: {len(matched)}/10 models")
        dnse = [float(future[m]["nse_drop"]) - float(historical[m]["nse_drop"]) for m in matched]
        dr = [float(future[m]["r_drop"]) - float(historical[m]["r_drop"]) for m in matched]
        dnse_mean, dnse_sd = mean_sd(dnse)
        dr_mean, dr_sd = mean_sd(dr)
        paired.append({"future_period": period, "region": region, "lead": lead,
                       "intervention": intervention, "n_paired_models": len(matched),
                       "models": ";".join(matched),
                       "future_minus_historical_nse_drop": dnse_mean,
                       "sd_paired_nse_change": dnse_sd,
                       "future_minus_historical_r_drop": dr_mean,
                       "sd_paired_r_change": dr_sd})
    write_csv(root / "summary" / "ablation_future_minus_historical_paired.csv", paired)
    return len(groups), len(paired)


def main():
    args = args_parse()
    args.output_dir = args.output_dir.resolve()
    if not list((args.output_dir / "individual").glob("*/*/ig/*.npz")) and not list(
        (args.output_dir / "individual").glob("*/*/ablation_skill.csv")
    ):
        raise SystemExit(
            f"Individual model results not found: {args.output_dir / 'individual'}\n"
            "Run compute_ig.py first and use the same --output-dir for aggregation."
        )
    n_ig = summarize_ig(args.output_dir, args.require_ten)
    n_abl, n_pairs = summarize_ablation(args.output_dir, args.require_ten)
    print(f"Saved summary: IG groups={n_ig}, ablation groups={n_abl}, future-historical pairs={n_pairs}")
    ig_csv = args.output_dir / "summary" / "ig_channel_share.csv"
    ablation_csv = args.output_dir / "summary" / "ablation_equal_model_means.csv"
    def read_rows(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))
    ig_rows = read_rows(ig_csv)
    ablation_rows = read_rows(ablation_csv)
    for period in sorted({row["period"] for row in ig_rows + ablation_rows}):
        ig_regions = {row["region"] for row in ig_rows if row["period"] == period}
        ablation_regions = {row["region"] for row in ablation_rows if row["period"] == period}
        print(f"  {period}: IG {len(ig_regions)} regions; ablation {len(ablation_regions)} regions")
        if settings.REGIONS_TO_RUN == ("all",) and (
            len(ig_regions) < len(GIORGI_21) or len(ablation_regions) < len(GIORGI_21)
        ):
            print("  WARNING: Some of the twenty-one regions are incomplete. This summary includes available regions only.")


if __name__ == "__main__":
    main()
