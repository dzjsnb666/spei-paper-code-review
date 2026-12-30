# -*- coding: utf-8 -*-
"""Construct input and target windows for absolute SPEI prediction.

Targets contain future SPEI states in standardized units.
The target representation is the future field itself.
"""
import numpy as np
import os
import torch
from torch.utils.data import TensorDataset, DataLoader, DistributedSampler
from torch.utils.data import Dataset


# ==============================================================================
# Shared utilities.
# ==============================================================================

def createXY(args, data):
    input_step = args.input_step
    predict_step = args.predict_step
    if data.ndim != 4:
        raise ValueError(f"Data must have shape (T,C,H,W), found {data.shape}.")
    if data.shape[0] < input_step + predict_step:
        raise ValueError(
            f"Time series too short: T={data.shape[0]}. At least {input_step + predict_step} months are required."
        )
    expected = (
        getattr(args, "surface_channels", data.shape[1]),
        getattr(args, "surface_lat", data.shape[2]),
        getattr(args, "surface_lon", data.shape[3]),
    )
    if tuple(data.shape[1:]) != expected:
        raise ValueError(
            f"Data dimensions differ from configuration: data={tuple(data.shape[1:])}, expected={expected}."
        )
    dataX = []
    dataY = []

    for i in range(len(data) - predict_step - input_step + 1):
        dataX.append(data[i:i + input_step])
        # Use the future field directly as the absolute-state prediction target.
        dataY.append(data[i + input_step: i + input_step + predict_step])

    dataX = np.asarray(dataX).astype(np.float32)
    dataY = np.asarray(dataY).astype(np.float32)

    return dataX, dataY


def get_dataloder(args, dataset, is_distributed=False):
    sampler = DistributedSampler(dataset, shuffle=False) if is_distributed else None
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, sampler=sampler, pin_memory=True,
                            drop_last=True)
    del dataset, sampler
    return dataloader


def get_constant_mask(mask_dir):
    data = np.load(mask_dir)['data']
    data = np.nan_to_num(data, nan=0.0)
    return torch.from_numpy(data)


# ==============================================================================
# ERA5 data loader for inputs already standardized with Z-scores.
# ==============================================================================
def get_dataset(flag, args):
    if flag == 'train':
        data = np.load(args.train_data_path)['data']
    elif flag == 'valid':
        data = np.load(args.valid_data_path)['data']
    elif flag == 'test':
        data = np.load(args.test_data_path)['data']

    data[data < -9999] = np.nan
    data[np.isnan(data)] = 0

    expected = (args.surface_channels, args.surface_lat, args.surface_lon)
    if data.ndim != 4 or tuple(data.shape[1:]) != expected:
        raise ValueError(
            f"Invalid ERA5 data shape: found {data.shape}, expected (T, {expected[0]},"
            f"{expected[1]}, {expected[2]})"
        )

    # Use identity normalization statistics.
    dummy_mean = np.zeros((1, args.surface_channels, 1, 1), dtype=np.float32)
    dummy_std = np.ones((1, args.surface_channels, 1, 1), dtype=np.float32)

    if flag == 'train':
        np.save(args.train_mean_path, dummy_mean)
        np.save(args.train_std_path, dummy_std)

    args.data_mean = dummy_mean
    args.data_std = dummy_std

    # Replace remaining Inf and NaN values with zero.
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    input_data, label_data = createXY(args, data)
    del data

    input_data, label_data = torch.Tensor(input_data), torch.Tensor(label_data)
    dataset = TensorDataset(input_data, label_data)
    del input_data, label_data

    return dataset


# ==============================================================================
# Memory-efficient dataset with lazy window slicing.
# ==============================================================================
class CMIP6DynamicDataset(Dataset):
    def __init__(self, data_list, input_step, predict_step):
        self.data_list = data_list
        self.input_step = input_step
        self.predict_step = predict_step

        if not data_list:
            raise ValueError("CMIP6DynamicDataset received an empty data list.")
        reference_shape = data_list[0].shape
        for index, data in enumerate(data_list):
            if data.shape != reference_shape:
                raise ValueError(
                    f"CMIP6 model {index} has shape {data.shape}, differing from the first model {reference_shape}."
                )
        self.T = reference_shape[0]
        self.samples_per_model = self.T - input_step - predict_step + 1
        self.num_models = len(data_list)
        self.total_samples = self.num_models * self.samples_per_model

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        model_idx = idx // self.samples_per_model
        time_idx = idx % self.samples_per_model

        X = self.data_list[model_idx][time_idx: time_idx + self.input_step]
        Y = self.data_list[model_idx][time_idx + self.input_step: time_idx + self.input_step + self.predict_step]

        return torch.from_numpy(X).float(), torch.from_numpy(Y).float()


# ==============================================================================
# CMIP6 pretraining loader restricted to '_pretrain.npz' files.
# ==============================================================================
def get_cmip6_pretrain_dataset(args, cmip6_dir, flag='train'):
    """
    Split the 1,452-month pretraining series (1850-1970):
    - Training: 1850-1960, the first 1,332 months.
    - Validation: 1961-1970, the final 120 months.
    """
    import os
    from tqdm import tqdm
    import numpy as np

    # Load only pretraining files to keep fine-tuning data outside this dataset.
    npz_files = [f for f in os.listdir(cmip6_dir) if f.endswith('_pretrain.npz')]
    npz_files.sort()

    # Fail early if the configured directory contains no pretraining files.
    if len(npz_files) == 0:
        raise FileNotFoundError(
            f"No files ending in '_pretrain.npz' were found in {cmip6_dir}. Check the path.")

    print(f"\nLoading {len(npz_files)} CMIP6 pretraining datasets for [{flag.upper()}] ...")

    SPLIT_IDX = 1332
    data_list = []

    for file_name in tqdm(npz_files, desc=f"Loading {flag}"):
        file_path = os.path.join(cmip6_dir, file_name)
        with np.load(file_path) as archive:
            data = np.asarray(archive['data'])
        expected = (args.surface_channels, args.surface_lat, args.surface_lon)
        if data.ndim != 4 or tuple(data.shape[1:]) != expected:
            raise ValueError(
                f"Invalid shape for {file_name}: found {data.shape}, expected (T, {expected[0]},"
                f"{expected[1]}, {expected[2]})"
            )

        # The data are already globally standardized. Replace non-finite values with zero.
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        if flag == 'train':
            data_sliced = data[:SPLIT_IDX]  # 1850 - 1960
        elif flag == 'valid':
            data_sliced = data[SPLIT_IDX:]  # 1961-1970, 120 months.
        else:
            raise ValueError("flag must be 'train' or 'valid'.")

        data_list.append(data_sliced.astype(np.float32))

    print(f"Pretraining arrays loaded. Constructing the lazy dataset ...")
    dataset = CMIP6DynamicDataset(data_list, args.input_step, args.predict_step)
    print(f"[{flag.upper()}] dataset ready. Total samples: {len(dataset)}")

    return dataset

# ==============================================================================
# Single-model CMIP6 fine-tuning loader for pre-standardized inputs.
# ==============================================================================
def get_cmip6_finetune_dataset(args, cmip6_dir, model_name, flag='train'):
    """
    Fine-tuning data splits:
    - train: first 360 months.
    - valid: months 360-539.
    - test: months 540 onward.
    """
    import os
    import numpy as np
    import torch
    from torch.utils.data import TensorDataset

    file_path = os.path.join(cmip6_dir, f"CMIP6_{model_name}_finetune.npz")
    with np.load(file_path) as archive:
        data = np.asarray(archive['data'])

    # Replace non-finite values.
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    # Use identity statistics for compatibility with prediction scripts.
    dummy_mean = np.zeros((1, data.shape[1], 1, 1), dtype=np.float32)
    dummy_std = np.ones((1, data.shape[1], 1, 1), dtype=np.float32)
    args.data_mean = dummy_mean
    args.data_std = dummy_std

    if flag == 'train':
        data_sliced = data[:360]
    elif flag == 'valid':
        data_sliced = data[360:540]
    elif flag == 'test':
        data_sliced = data[540:]
    else:
        raise ValueError("flag must be 'train', 'valid' or 'test'.")

    dataX, dataY = createXY(args, data_sliced)
    dataset = TensorDataset(torch.Tensor(dataX), torch.Tensor(dataY))

    print(f"[{model_name}] {flag.upper()} dataset ready. Samples: {len(dataset)}")

    return dataset
