# -*- coding: utf-8 -*-

import argparse


def Experiment():
    parser = argparse.ArgumentParser(description="Train Models")

    # Basic parameters.
    parser.add_argument("--target", type=str, default='SPEI', help="target variable")
    parser.add_argument("--lambda_all", default=1, type=float, help="weight of loss")
    parser.add_argument("--distributed_training", default=False, type=bool, help="distributed training")
    parser.add_argument("--batch_size", default=2, type=int, help="batch size per GPU")

    # Set data paths through the shared configuration.
    parser.add_argument('--transfer_model_save_dir', type=str, default='./transfer_checkpoints')
    parser.add_argument('--model_save_dir', type=str, default='./checkpoints')
    parser.add_argument('--train_data_path', type=str, default='')
    parser.add_argument('--valid_data_path', type=str, default='')
    parser.add_argument('--test_data_path', type=str, default='')
    parser.add_argument('--train_mean_path', type=str, default='')
    parser.add_argument('--train_std_path', type=str, default='')

    # Model sequence-length settings, including SwinST.
    parser.add_argument('--input_step', type=int, default=12)
    parser.add_argument('--predict_step', type=int, default=12)
    parser.add_argument("--num_epochs", default=30, type=int, help="train epoch number")
    parser.add_argument("--num_warmup_epochs", default=1, type=int, help="warmup epoch number")
    parser.add_argument("--time_scale", default='month', type=str, help="time scale:week or month")

    # Distributed execution parameters.
    parser.add_argument('--local_rank', type=int, default=0, help='local rank for DistributedDataParallel')
    parser.add_argument('--world_size', type=int, default=1, help='number of nodes for distributed training')

    args = parser.parse_args()

    return args