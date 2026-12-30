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
import gc
from torch.utils.data import TensorDataset

# Use modules compatible with pre-standardized Z-score data.
from training.data_loader import createXY
from training.model_factory import ModelFactor
from training.training_config import BATCH_SIZE, CKPT_CMIP6_SSP_ROOT, DATA_CMIP6_SSP, EARLY_STOPPING_PATIENCE, FINETUNE_LR, FINETUNE_MIN_LR, MODEL_NAMES, SSP_SCENARIOS, configure_common_args, pretrain_checkpoint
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


def get_ssp_dataset(args, cmip6_dir, model_name, ssp_name, flag='train'):
    file_path = os.path.join(cmip6_dir, f"CMIP6_{model_name}_{ssp_name}_75yr.npz")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")

    data = np.load(file_path)['data']
    data[data < -9999] = np.nan

    # Use identity normalization statistics for globally standardized inputs.
    channels = data.shape[1]
    args.data_mean = np.zeros((1, channels, 1, 1), dtype=np.float32)
    args.data_std = np.ones((1, channels, 1, 1), dtype=np.float32)

    if flag == 'train':
        data_sliced = data[:360]
    elif flag == 'valid':
        data_sliced = data[360:540]
    elif flag == 'test':
        data_sliced = data[540:]
    else:
        raise ValueError("flag Error")

    # Replace non-finite values with zero after loading standardized data.
    data_normalized = np.nan_to_num(data_sliced, nan=0.0, posinf=0.0, neginf=0.0)

    dataX, dataY = createXY(args, data_normalized)
    dataset = TensorDataset(torch.Tensor(dataX), torch.Tensor(dataY))
    print(f"[{model_name} - {ssp_name.upper()}] {flag.upper()} dataset ready. Samples: {len(dataset)}")
    return dataset


def finetune_ssp_single(args, cmip6_model_name, ssp_name, pretrain_ckpt_path, cmip6_processed_dir):
    print(f"\n" + "=" * 60)
    print(f"Fine-tuning model: [{cmip6_model_name} -> {ssp_name.upper()}] (2025-2069)")
    print("=" * 60)

    set_seed()
    torch.cuda.set_device(0)
    args.local_rank = 0

    try:
        train_dataset = get_ssp_dataset(args, cmip6_processed_dir, cmip6_model_name, ssp_name, flag='train')
        valid_dataset = get_ssp_dataset(args, cmip6_processed_dir, cmip6_model_name, ssp_name, flag='valid')
    except FileNotFoundError as e:
        print(e)
        return  # Skip this model when required data are missing.

    save_mean_path = os.path.join(args.model_save_dir, 'train_mean.npy')
    save_std_path = os.path.join(args.model_save_dir, 'train_std.npy')
    os.makedirs(args.model_save_dir, exist_ok=True)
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

    if os.path.exists(pretrain_ckpt_path):
        model_factory.load_pretrained(pretrain_ckpt_path)
    else:
        raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrain_ckpt_path}")

    args.checkpoint_dir = args.model_save_dir

    early_count = 0
    for epoch in range(args.num_epochs):
        args.training = True
        train_bar = tqdm(train_dataloader, desc=f"Epoch {epoch}/{args.num_epochs} [{ssp_name.upper()}-Train]")
        for input_data, label_data in train_bar:
            input_data, label_data = input_data.cuda(), label_data.cuda()
            target_spei = label_data[:, :, 0:1, :, :]
            _, loss = model_factory.train(input_data, target_spei, mask=mask_tensor)
            train_bar.set_description(desc=f"[Epoch {epoch}] Loss: {loss:.4f}")

        args.training = False
        valid_bar = tqdm(valid_dataloader, desc=f"Epoch {epoch}/{args.num_epochs} [{ssp_name.upper()}-Valid]")
        for input_data, label_data in valid_bar:
            input_data, label_data = input_data.cuda(), label_data.cuda()
            target_spei_valid = label_data[:, :, 0:1, :, :]
            _, valid_loss = model_factory.valid(input_data, target_spei_valid, mask=mask_tensor)
            valid_bar.set_description(desc=f"[Epoch {epoch}] Valid Loss: {valid_loss:.4f}")

        model_factory.loss_plot(epoch)
        checkpoint_path = os.path.join(args.checkpoint_dir, f"{args.model_name}_ssp_best.ckpt")
        valid_loss_all, net_param = model_factory.get_valid_loss()

        if valid_loss_all[-1] <= min(valid_loss_all):
            early_count = 0
            model_factory.save_checkpoint(checkpoint_path, epoch)
            print(f"Best fine-tuned checkpoint saved: {checkpoint_path}")
        else:
            early_count += 1
            if early_count >= EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping triggered for {ssp_name.upper()}.")
                break

    del model_factory, train_dataloader, valid_dataloader
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    args = Experiment()
    configure_common_args(args)
    args.num_epochs = 20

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

        pretrain_ckpt = str(pretrain_checkpoint(args.model_name))

        for cmip6_model_name in model_names:
            for ssp_name in ssp_scenarios:
                args.model_save_dir = str(
                    CKPT_CMIP6_SSP_ROOT
                    / args.model_name
                    / f"{cmip6_model_name}_{ssp_name}"
                )
                finetune_ssp_single(args, cmip6_model_name, ssp_name, pretrain_ckpt, cmip6_processed_dir)
