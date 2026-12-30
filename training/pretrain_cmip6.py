# -*- coding: utf-8 -*-
import os
import sys
import gc
import random
from tqdm import tqdm
import numpy as np
import torch
import time
import warnings

os.environ['USE_LIBUV'] = '0'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# Use dedicated data loaders, model factories and output paths for absolute prediction.
from training.data_loader import get_cmip6_pretrain_dataset
from training.model_factory import ModelFactor
from training.training_config import BATCH_SIZE, CKPT_PRETRAIN_ROOT, DATA_CMIP6_PRETRAIN, MODEL_NAMES, PRETRAIN_LR, PRETRAIN_MIN_LR, RANDOM_SEED, configure_common_args
from experiment_args import Experiment

sys.path.append("../../")
warnings.filterwarnings("ignore")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main_worker(args, train_dataset, valid_dataset):
    torch.cuda.set_device(0)
    args.local_rank = 0
    print(f"\n" + "=" * 50)
    print(f"Starting pretraining for {args.model_name}.")
    print(f"Batch size: {args.batch_size}")
    print("=" * 50)

    set_seed(RANDOM_SEED)

    # Read windows lazily and shuffle the training samples.
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True, drop_last=True
    )
    valid_dataloader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, pin_memory=True, drop_last=False
    )

    args.n_iter_per_epoch = len(train_dataloader)
    args.training = True

    try:
        mask_np = np.load(os.path.join(PROJECT_ROOT, 'era5_processed_dataset/land_sea_mask.npz'))['data']
        mask_tensor = torch.FloatTensor(mask_np).unsqueeze(0).unsqueeze(0).unsqueeze(0).cuda(args.local_rank)
    except Exception as e:
        mask_tensor = None
        print("land_sea_mask.npz was not loaded. The loss will be computed without a land mask.")

    # Instantiate the model and transfer it to the GPU.
    args.learning_rate = PRETRAIN_LR
    args.min_learning_rate = PRETRAIN_MIN_LR
    model = ModelFactor(args)
    model.network = model.model.cuda()

    args.checkpoint_dir = args.model_save_dir + '/' + args.model_name
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    early_count = 0
    for epoch in range(0, args.num_epochs):
        stop_flag = 0
        args.training = True

        # Pretraining loop.
        train_stf_bar = tqdm(train_dataloader, desc=f"[{args.model_name}] Epoch {epoch}/{args.num_epochs} [Train]")
        for idx1, (train_input_data, train_label_data) in enumerate(train_stf_bar):
            train_input_data = train_input_data.cuda(args.local_rank)
            train_label_data = train_label_data.cuda(args.local_rank)

            target_spei = train_label_data[:, :, 0:1, :, :]
            label_gen, loss = model.train(train_input_data, target_spei, mask=mask_tensor)

            train_stf_bar.set_description(desc=f"[{args.model_name}][{epoch}/{args.num_epochs}] Train Loss: {loss:.4f}")

        torch.cuda.empty_cache()

        # Validation loop.
        args.training = False
        valid_bar = tqdm(valid_dataloader, desc=f"[{args.model_name}] Epoch {epoch}/{args.num_epochs} [Valid]")
        for idx1, (valid_input_data, valid_label_data) in enumerate(valid_bar):
            valid_input_data = valid_input_data.cuda(args.local_rank)
            valid_label_data = valid_label_data.cuda(args.local_rank)

            target_spei_valid = valid_label_data[:, :, 0:1, :, :]
            label_gen, valid_loss = model.valid(valid_input_data, target_spei_valid, mask=mask_tensor)

            valid_bar.set_description(
                desc=f"[{args.model_name}][{epoch}/{args.num_epochs}] Valid Loss: {valid_loss:.4f}")

        torch.cuda.empty_cache()

        # Evaluate and save the best checkpoint.
        model.loss_plot(epoch)
        checkpoint_path = os.path.join(args.checkpoint_dir, f"{args.model_name}_pretrain_best.ckpt")
        valid_loss_all, _ = model.get_valid_loss()

        # Update the checkpoint when validation loss improves.
        if valid_loss_all[-1] <= min(valid_loss_all):
            early_count = 0
            model.save_checkpoint(checkpoint_path, epoch)
            print(f"Validation improved. Checkpoint saved: {checkpoint_path}")
            # Remove older checkpoints.
            for file in os.listdir(args.checkpoint_dir):
                if file != os.path.basename(checkpoint_path) and file.endswith('.ckpt'):
                    os.remove(os.path.join(args.checkpoint_dir, file))
        else:
            early_count += 1
            if early_count >= 5:  # Stop after five epochs without improvement.
                print(f"\nEarly stopping: validation loss has not improved. Ending {args.model_name} pretraining.")
                stop_flag = 1

        if stop_flag == 1:
            break

    print(f"{args.model_name} pretraining complete.\n")


if __name__ == "__main__":
    args = Experiment()

    configure_common_args(args)
    cmip6_processed_dir = str(DATA_CMIP6_PRETRAIN)
    args.distributed_training = False
    args.pretrained_model = False
    args.TeacherForcing = False

    args.num_epochs = 15

    # ==============================================================================
    # Use identity normalization statistics for data already standardized with Z-scores.
    # ==============================================================================
    args.data_mean = np.zeros((1, args.in_shape[1], 1, 1), dtype=np.float32)
    args.data_std = np.ones((1, args.in_shape[1], 1, 1), dtype=np.float32)

    # Baseline model list.
    models_to_train = list(MODEL_NAMES)

    # Load datasets using the shared lazy window loader.
    print("Loading shared datasets for all models ...")
    train_dataset = get_cmip6_pretrain_dataset(args, cmip6_processed_dir, flag='train')
    valid_dataset = get_cmip6_pretrain_dataset(args, cmip6_processed_dir, flag='valid')

    # Train each configured baseline model.
    for current_model in models_to_train:
        gc.collect()
        torch.cuda.empty_cache()

        args.model_name = current_model
        args.batch_size = BATCH_SIZE.get(current_model, 2)

        # Use the standardized-data checkpoint directory.
        args.model_save_dir = str(CKPT_PRETRAIN_ROOT / f"{args.model_name}_12-12")
        os.makedirs(args.model_save_dir, exist_ok=True)

        try:
            main_worker(args, train_dataset, valid_dataset)
        except Exception as e:
            print(f"\nTraining failed for {current_model}: {e}")
            continue

    print("\nPretraining complete for all configured baseline models.")
