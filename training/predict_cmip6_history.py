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

# Use modules compatible with pre-standardized Z-score data.
from training.data_loader import get_cmip6_finetune_dataset
from training.model_factory import ModelFactor
from training.training_config import BATCH_SIZE, CKPT_CMIP6_HIST_ROOT, DATA_CMIP6_HISTORICAL, MODEL_NAMES, RESULT_CMIP6_HIST_ROOT, configure_common_args
from experiment_args import Experiment


def run_prediction(args, cmip6_model_name, cmip6_processed_dir):
    print(f"\n" + "=" * 60)
    print(f"Predicting and plotting: [{cmip6_model_name}]")
    print("=" * 60)

    # Use the corresponding fine-tuned checkpoint directory.
    ft_save_dir = str(
        CKPT_CMIP6_HIST_ROOT / f"{args.model_name}_12-12" / cmip6_model_name
    )
    args.train_mean_path = os.path.join(ft_save_dir, 'train_mean.npy')
    args.train_std_path = os.path.join(ft_save_dir, 'train_std.npy')

    # Explicitly use identity normalization statistics for the standardized inputs.
    args.data_mean = np.zeros((1, args.in_shape[1], 1, 1), dtype=np.float32)
    args.data_std = np.ones((1, args.in_shape[1], 1, 1), dtype=np.float32)

    print(f"Loading the [{cmip6_model_name}] test dataset (1985-2014) ...")
    test_dataset = get_cmip6_finetune_dataset(args, cmip6_processed_dir, cmip6_model_name, flag='test')
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model_factory = ModelFactor(args)
    best_ckpt = os.path.join(ft_save_dir, f"{args.model_name}_ft_{cmip6_model_name}_best.ckpt")

    # Support existing filename conventions.
    if not os.path.exists(best_ckpt):
        best_ckpt = os.path.join(ft_save_dir, f"{args.model_name}_ft_best.ckpt")

    if not os.path.exists(best_ckpt):
        print(f"Skipping {cmip6_model_name}: fine-tuned checkpoint not found: {best_ckpt}")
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

    # =======================================================
    # Keep predictions in standardized SPEI units without inverse normalization.
    # =======================================================
    # spei_std = args.data_std[0, 0:1, :, :]
    # spei_mean = args.data_mean[0, 0:1, :, :]
    # preds = preds * spei_std + spei_mean
    # targets = targets * spei_std + spei_mean

    mask_np = np.load(args.land_sea_mask_path)['data']
    mask_bool = mask_np.squeeze() == 1

    r_list = []
    print(f"\n[{cmip6_model_name}] prediction skill (Pearson correlation):")
    for t in range(args.predict_step):
        p_flat = preds[:, t, 0, :, :][..., mask_bool].flatten()
        t_flat = targets[:, t, 0, :, :][..., mask_bool].flatten()
        r = np.corrcoef(p_flat, t_flat)[0, 1]
        r_list.append(r)
        print(f"   Month {t + 1}: R = {r:.4f}")

    # =========================================================
    # Plot correlation against forecast lead.
    # =========================================================
    # Set the result output path.
    results_dir = str(
        RESULT_CMIP6_HIST_ROOT / args.model_name / f"{cmip6_model_name}_-12-12"
    )
    os.makedirs(results_dir, exist_ok=True)

    plt.figure(figsize=(10, 6))
    months = np.arange(1, args.predict_step + 1)

    # Plot a line with circular markers.
    plt.plot(months, r_list, marker='o', color='#d62728', linewidth=2.5, label=f'{cmip6_model_name} (Finetuned)')

    plt.title(f'Prediction Skill over Lead Time: {cmip6_model_name}', fontsize=15, pad=15)
    plt.xlabel('Lead Time (Months)', fontsize=13)
    plt.ylabel('Pearson Correlation (R)', fontsize=13)
    plt.xticks(months)
    plt.ylim(0, 1.0)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    # Annotate each point with its value.
    for x, y in zip(months, r_list):
        plt.text(x, y + 0.02, f'{y:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # Save the figure.
    save_png_path = os.path.join(results_dir, f"{cmip6_model_name}_correlation_trend.png")
    plt.savefig(save_png_path, dpi=300, bbox_inches='tight')
    plt.close()  # Close the figure to release memory.
    print(f"\nCorrelation plot saved: {save_png_path}")

    # Save the prediction arrays.
    npz_path = os.path.join(results_dir, f"{cmip6_model_name}_predictions.npz")
    np.savez_compressed(npz_path, preds=preds, targets=targets, correlation=r_list)
    print(f"[{cmip6_model_name}] prediction arrays saved: {npz_path}")

    # Release memory.
    del model, model_factory, test_dataloader, preds, targets
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    args = Experiment()
    configure_common_args(args)
    args.n_iter_per_epoch = 1
    args.num_warmup_epochs = 1

    cmip6_processed_dir = str(DATA_CMIP6_HISTORICAL)
    npz_files = [f for f in os.listdir(cmip6_processed_dir) if f.endswith('_finetune.npz')]
    model_names = [f.replace('CMIP6_', '').replace('_finetune.npz', '') for f in npz_files]
    model_names.sort()

    # Use model names recognized by the model factory.
    models_to_train = list(MODEL_NAMES)

    for current_model in models_to_train:
        args.model_name = current_model
        args.batch_size = BATCH_SIZE.get(current_model, 2)

        for cmip6_model_name in model_names:
            try:
                run_prediction(args, cmip6_model_name, cmip6_processed_dir)
            except Exception as e:
                print(f"\nPrediction failed for {current_model} - {cmip6_model_name}: {e}")

    print("\nCMIP6 prediction and plotting finished for all configured DL models.")
