# -*- coding: utf-8 -*-
import os
import sys

os.environ['USE_LIBUV'] = '0'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import gc
from torch.utils.data import TensorDataset

# Use modules compatible with pre-standardized Z-score data.
from training.data_loader import createXY
from training.model_factory import ModelFactor
from training.training_config import BATCH_SIZE, CKPT_CMIP6_SSP_ROOT, DATA_CMIP6_SSP, MODEL_NAMES, RESULT_CMIP6_SSP_ROOT, SSP_SCENARIOS, configure_common_args
from experiment_args import Experiment


def get_ssp_dataset(args, cmip6_dir, model_name, ssp_name, flag='test'):
    file_path = os.path.join(cmip6_dir, f"CMIP6_{model_name}_{ssp_name}_75yr.npz")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")

    data = np.load(file_path)['data']
    data[data < -9999] = np.nan

    # Use identity statistics for pre-standardized data.
    channels = data.shape[1]
    args.data_mean = np.zeros((1, channels, 1, 1), dtype=np.float32)
    args.data_std = np.ones((1, channels, 1, 1), dtype=np.float32)

    if flag == 'test':
        data_sliced = data[540:]  # 2070-2099, the final thirty years.
    else:
        raise ValueError("The prediction script accepts only test data.")

    data_normalized = np.nan_to_num(data_sliced, nan=0.0, posinf=0.0, neginf=0.0)

    dataX, dataY = createXY(args, data_normalized)
    dataset = TensorDataset(torch.Tensor(dataX), torch.Tensor(dataY))
    return dataset


def run_ssp_prediction(args, cmip6_model_name, ssp_name, cmip6_processed_dir):
    print(f"\n" + "=" * 60)
    print(f"Predicting and plotting: [{cmip6_model_name} -> {ssp_name.upper()}] (2070-2099)")
    print("=" * 60)

    ft_save_dir = str(
        CKPT_CMIP6_SSP_ROOT / args.model_name / f"{cmip6_model_name}_{ssp_name}"
    )
    args.train_mean_path = os.path.join(ft_save_dir, 'train_mean.npy')
    args.train_std_path = os.path.join(ft_save_dir, 'train_std.npy')

    if not os.path.exists(args.train_mean_path):
        print(f"Skipping {cmip6_model_name} {ssp_name.upper()}: scenario normalization metadata not found.")
        return

    # Use identity normalization statistics.
    args.data_mean = np.zeros((1, args.in_shape[1], 1, 1), dtype=np.float32)
    args.data_std = np.ones((1, args.in_shape[1], 1, 1), dtype=np.float32)

    print(f"Loading the test dataset ...")
    try:
        test_dataset = get_ssp_dataset(args, cmip6_processed_dir, cmip6_model_name, ssp_name, flag='test')
    except FileNotFoundError as e:
        print(e)
        return

    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model_factory = ModelFactor(args)
    best_ckpt = os.path.join(ft_save_dir, f"{args.model_name}_ssp_best.ckpt")

    if not os.path.exists(best_ckpt):
        print(f"Skipping {cmip6_model_name} {ssp_name.upper()}: checkpoint not found: {best_ckpt}")
        return

    print(f"Loading fine-tuned checkpoint ...")
    model_factory.load_model(best_ckpt)
    model = model_factory.model.cuda().eval()

    all_preds, all_targets = [], []
    print("Running prediction inference ...")
    with torch.no_grad():
        for input_data, target_data in tqdm(test_dataloader, desc="Inference"):
            input_data = input_data.cuda()
            target_spei = target_data[:, :, 0:1, :, :].cuda()
            output = model(input_data)
            all_preds.append(output.cpu().numpy())
            all_targets.append(target_spei.cpu().numpy())

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # Keep predictions in standardized units without inverse normalization.
    mask_np = np.load(args.land_sea_mask_path)['data']
    mask_bool = mask_np.squeeze() == 1

    r_list = []
    print(f"\n{ssp_name.upper()} prediction agreement (Pearson correlation):")
    for t in range(args.predict_step):
        p_flat = preds[:, t, 0, :, :][..., mask_bool].flatten()
        t_flat = targets[:, t, 0, :, :][..., mask_bool].flatten()
        r = np.corrcoef(p_flat, t_flat)[0, 1]
        r_list.append(r)
        print(f"   Month {t + 1}: R = {r:.4f}")

    results_dir = str(RESULT_CMIP6_SSP_ROOT / args.model_name / cmip6_model_name)
    os.makedirs(results_dir, exist_ok=True)

    plt.figure(figsize=(10, 6))
    months = np.arange(1, args.predict_step + 1)

    line_color = '#d62728' if '585' in ssp_name else ('#2ca02c' if '126' in ssp_name else '#ff7f0e')
    plt.plot(months, r_list, marker='o', color=line_color, linewidth=2.5,
             label=f'{cmip6_model_name} ({ssp_name.upper()})')

    plt.title(f'Future Prediction Consistency (2070-2099): {ssp_name.upper()}', fontsize=15, pad=15)
    plt.xlabel('Lead Time (Months)', fontsize=13)
    plt.ylabel('Pearson Correlation (R)', fontsize=13)
    plt.xticks(months)
    plt.ylim(0, 1.0)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    for x, y in zip(months, r_list):
        plt.text(x, y + 0.02, f'{y:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

    save_png_path = os.path.join(results_dir, f"{cmip6_model_name}_{ssp_name}_correlation_trend.png")
    plt.savefig(save_png_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n{ssp_name.upper()} correlation plot saved: {save_png_path}")

    npz_path = os.path.join(results_dir, f"{cmip6_model_name}_{ssp_name}_predictions.npz")
    np.savez_compressed(npz_path, preds=preds, targets=targets, correlation=r_list)
    print(f"[{ssp_name.upper()}] predictions saved: {npz_path}")

    del model, model_factory, test_dataloader, preds, targets
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    args = Experiment()
    configure_common_args(args)
    args.n_iter_per_epoch = 1
    args.num_warmup_epochs = 1

    cmip6_processed_dir = str(DATA_CMIP6_SSP)

    # Find '_75yr.npz' files and extract unique model names from their suffixes.
    npz_files = [f for f in os.listdir(cmip6_processed_dir) if f.endswith('_75yr.npz')]
    if len(npz_files) == 0:
        raise FileNotFoundError(f"No '_75yr.npz' files were found. Check the configured directory.")

    model_names = list(set([f.replace('CMIP6_', '').split('_ssp')[0] for f in npz_files]))
    model_names.sort()

    ssp_scenarios = list(SSP_SCENARIOS)
    models_to_train = list(MODEL_NAMES)

    print(f"\nFound {len(model_names)} CMIP6 models. Starting the processing pipeline.")

    for current_model in models_to_train:
        args.model_name = current_model
        args.batch_size = BATCH_SIZE.get(current_model, 2)

        for cmip6_model_name in model_names:
            for ssp_name in ssp_scenarios:
                try:
                    run_ssp_prediction(args, cmip6_model_name, ssp_name, cmip6_processed_dir)
                except Exception as e:
                    print(f"\nPrediction failed for {current_model} - {cmip6_model_name} - {ssp_name}: {e}")
