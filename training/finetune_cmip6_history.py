# -*- coding: utf-8 -*-
import os
import sys

os.environ['USE_LIBUV'] = '0'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

import random
from tqdm import tqdm
import numpy as np
import torch
import warnings
import gc  # Import garbage collection.

# Use modules compatible with pre-standardized Z-score data.
from training.data_loader import get_cmip6_finetune_dataset
from training.model_factory import ModelFactor
from training.training_config import BATCH_SIZE, CKPT_CMIP6_HIST_ROOT, DATA_CMIP6_HISTORICAL, EARLY_STOPPING_PATIENCE, FINETUNE_LR, FINETUNE_MIN_LR, MODEL_NAMES, configure_common_args, pretrain_checkpoint
from experiment_args import Experiment

warnings.filterwarnings("ignore")


def set_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def finetune_single(args, cmip6_model_name, pretrain_ckpt_path, cmip6_processed_dir):
    print(f"\n" + "=" * 60)
    print(f"Fine-tuning model: [{cmip6_model_name}]")
    print("=" * 60)

    set_seed()
    torch.cuda.set_device(0)
    args.local_rank = 0

    # 1. Load fine-tuning training and validation datasets.
    train_dataset = get_cmip6_finetune_dataset(args, cmip6_processed_dir, cmip6_model_name, flag='train')
    valid_dataset = get_cmip6_finetune_dataset(args, cmip6_processed_dir, cmip6_model_name, flag='valid')

    # Store identity normalization statistics because the data are already standardized.
    if not hasattr(args, 'data_mean'):
        args.data_mean = np.zeros((1, args.in_shape[1], 1, 1), dtype=np.float32)
        args.data_std = np.ones((1, args.in_shape[1], 1, 1), dtype=np.float32)

    save_mean_path = os.path.join(args.model_save_dir, cmip6_model_name, 'train_mean.npy')
    save_std_path = os.path.join(args.model_save_dir, cmip6_model_name, 'train_std.npy')
    os.makedirs(os.path.join(args.model_save_dir, cmip6_model_name), exist_ok=True)
    np.save(save_mean_path, args.data_mean)
    np.save(save_std_path, args.data_std)

    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                                                   drop_last=True)
    valid_dataloader = torch.utils.data.DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False,
                                                   drop_last=False)

    args.n_iter_per_epoch = len(train_dataloader)

    try:
        mask_np = np.load(args.land_sea_mask_path)['data']
        mask_tensor = torch.FloatTensor(mask_np).unsqueeze(0).unsqueeze(0).unsqueeze(0).cuda()
    except:
        mask_tensor = None

    args.learning_rate = FINETUNE_LR
    args.min_learning_rate = FINETUNE_MIN_LR
    model_factory = ModelFactor(args)
    model_factory.network = model_factory.model.cuda()

    # 2. Load the pretrained checkpoint.
    if os.path.exists(pretrain_ckpt_path):
        model_factory.load_pretrained(pretrain_ckpt_path)
        print(f"Loaded pretrained checkpoint: {os.path.basename(pretrain_ckpt_path)}")
    else:
        raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrain_ckpt_path}")

    args.checkpoint_dir = os.path.join(args.model_save_dir, cmip6_model_name)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    early_count = 0
    for epoch in range(args.num_epochs):
        args.training = True
        train_bar = tqdm(train_dataloader, desc=f"Epoch {epoch}/{args.num_epochs} [FT-Train]")
        for input_data, label_data in train_bar:
            input_data, label_data = input_data.cuda(), label_data.cuda()
            target_spei = label_data[:, :, 0:1, :, :]
            _, loss = model_factory.train(input_data, target_spei, mask=mask_tensor)
            train_bar.set_description(desc=f"[Epoch {epoch}] FT Loss: {loss:.4f}")

        args.training = False
        valid_bar = tqdm(valid_dataloader, desc=f"Epoch {epoch}/{args.num_epochs} [FT-Valid]")
        for input_data, label_data in valid_bar:
            input_data, label_data = input_data.cuda(), label_data.cuda()
            target_spei_valid = label_data[:, :, 0:1, :, :]
            _, valid_loss = model_factory.valid(input_data, target_spei_valid, mask=mask_tensor)
            valid_bar.set_description(desc=f"[Epoch {epoch}] FT Valid Loss: {valid_loss:.4f}")

        model_factory.loss_plot(epoch)
        checkpoint_path = os.path.join(args.checkpoint_dir, f"{args.model_name}_ft_best.ckpt")
        valid_loss_all, net_param = model_factory.get_valid_loss()

        if valid_loss_all[-1] <= min(valid_loss_all):
            early_count = 0
            model_factory.save_checkpoint(checkpoint_path, epoch)
            print(f"Best fine-tuned checkpoint saved: {checkpoint_path}")
        else:
            early_count += 1
            if early_count >= EARLY_STOPPING_PATIENCE:
                print("\nEarly stopping triggered. Fine-tuning finished.")
                break

    # Release cached memory.
    del model_factory, train_dataloader, valid_dataloader
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    args = Experiment()
    configure_common_args(args)
    args.num_epochs = 20

    cmip6_processed_dir = str(DATA_CMIP6_HISTORICAL)
    npz_files = [f for f in os.listdir(cmip6_processed_dir) if f.endswith('_finetune.npz')]
    model_names = [f.replace('CMIP6_', '').replace('_finetune.npz', '') for f in npz_files]
    model_names.sort()

    # Use model names recognized by the model factory.
    models_to_train = list(MODEL_NAMES)

    print(f"\nFound {len(model_names)} climate models. Starting CMIP6 fine-tuning for {len(models_to_train)} DL models.")

    for current_model in models_to_train:
        args.model_name = current_model
        args.batch_size = BATCH_SIZE.get(current_model, 2)

        # Locate the checkpoint produced by pretraining.
        pretrain_ckpt = str(pretrain_checkpoint(args.model_name))
        # Create the fine-tuning output directory for this model.
        args.model_save_dir = str(CKPT_CMIP6_HIST_ROOT / f"{args.model_name}_12-12")

        for cmip6_model_name in model_names:
            try:
                finetune_single(args, cmip6_model_name, pretrain_ckpt, cmip6_processed_dir)
            except Exception as e:
                print(f"\nFine-tuning failed for {current_model} - {cmip6_model_name}: {e}")

    print("\nHistorical CMIP6 fine-tuning finished for all configured DL models.")
