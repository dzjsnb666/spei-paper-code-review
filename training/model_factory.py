# -*- coding: utf-8 -*-
"""Shared model factory, loss and checkpoint management for five absolute-prediction models."""
from __future__ import annotations

import csv
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class ModelFactor:
    """Model factory compatible with the original experiment entry points.

    Predict the next twelve monthly SPEI states directly.
    Use land-area and lead-weighted MAE plus 0.1 times the spatial spectral loss.
    """

    def __init__(self, args):
        if getattr(args, "prediction_mode", None) != "absolute":
            raise ValueError("The absolute-prediction model factory requires args.prediction_mode == 'absolute'.")

        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model(args).to(self.device)
        self.model.apply(initialize_weights)
        self.network = self.model

        self.base_lr = float(getattr(args, "learning_rate", 5e-5))
        self.min_lr = float(getattr(args, "min_learning_rate", 5e-6))
        self.weight_decay = float(getattr(args, "weight_decay", 3e-6))
        self.fft_loss_weight = float(getattr(args, "fft_loss_weight", 0.1))

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.base_lr, weight_decay=self.weight_decay
        )
        self.steps_per_epoch = max(1, int(args.n_iter_per_epoch))
        self.total_steps = max(1, int(args.num_epochs) * self.steps_per_epoch)
        self.warmup_steps = min(
            max(0, int(args.num_warmup_epochs) * self.steps_per_epoch),
            max(0, self.total_steps - 1),
        )
        self.global_step = 0

        amp_enabled = self.device.type == "cuda"
        self.amp_enabled = amp_enabled
        self.scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

        self.train_stf_loss: list[float] = []
        self.valid_loss: list[float] = []
        self.train_stf_loss_all: list[float] = []
        self.valid_loss_all: list[float] = []
        self.start_epoch = 0

        count = sum(parameter.numel() for parameter in self.model.parameters()) / 1e6
        print(f"Model: {args.model_name} | Prediction mode: absolute | Parameters: {count:.3f} M")

    @staticmethod
    def _build_model(args):
        if args.model_name == "ConvLSTM":
            from models.convlstm_model import ConvLSTM_Model_Absolute
            return ConvLSTM_Model_Absolute(args)
        if args.model_name == "PredRNN":
            from models.predrnn_model import PredRNN_Model_Absolute
            return PredRNN_Model_Absolute(args)
        if args.model_name == "SimVP":
            from models.simvp_model import SimVP_Model
            return SimVP_Model(args)
        if args.model_name == "SwinLSTM":
            from models.swinlstm_model import SwinLSTM_Model
            return SwinLSTM_Model(args)
        if args.model_name == "SwinST_7var315":
            from models.swinst_model import SwinST_Model
            return SwinST_Model(args)
        raise ValueError(f"Unknown model name: {args.model_name}")

    def _learning_rate(self) -> float:
        if self.warmup_steps and self.global_step < self.warmup_steps:
            return self.base_lr * float(self.global_step + 1) / float(self.warmup_steps)

        decay_steps = max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, (self.global_step - self.warmup_steps) / decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def _set_step_learning_rate(self):
        learning_rate = self._learning_rate()
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

    def _autocast_context(self):
        if not self.amp_enabled:
            return nullcontext()
        return torch.cuda.amp.autocast(dtype=torch.bfloat16)

    def _loss(self, prediction, target, mask=None):
        prediction = prediction.float()
        target = target.float()
        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ: prediction={tuple(prediction.shape)},"
                f"target={tuple(target.shape)}"
            )

        height = target.shape[-2]
        half_cell = 90.0 / height
        latitudes = torch.linspace(
            90.0 - half_cell, -90.0 + half_cell, height,
            device=target.device, dtype=target.dtype,
        )
        latitude_weight = torch.cos(torch.deg2rad(latitudes)).view(1, 1, 1, height, 1)
        latitude_weight = latitude_weight / latitude_weight.mean().clamp_min(1e-12)
        lead_weight = torch.linspace(
            2.0, 1.0, target.shape[1], device=target.device, dtype=target.dtype
        ).view(1, target.shape[1], 1, 1, 1)

        finite = torch.isfinite(target) & torch.isfinite(prediction)
        if mask is not None:
            land = mask.to(target.device, dtype=torch.bool).expand_as(target)
            finite = finite & land
        if not finite.any():
            raise ValueError("The batch contains no valid land cells for loss calculation.")

        absolute_error = torch.abs(prediction - target)
        mae_loss = (absolute_error * latitude_weight * lead_weight)[finite].mean()

        # Compute spectral differences after setting ocean and invalid cells to zero.
        spectral_mask = finite.to(target.dtype)
        prediction_fft = torch.fft.rfft2(prediction * spectral_mask, dim=(-2, -1), norm="ortho")
        target_fft = torch.fft.rfft2(target * spectral_mask, dim=(-2, -1), norm="ortho")
        fft_loss = torch.abs(prediction_fft - target_fft).mean()
        return mae_loss + self.fft_loss_weight * fft_loss

    def train(self, input_data, label, mask=None, teacher_pred=None):
        del teacher_pred  # Knowledge distillation is disabled for this experiment.
        self.model.train()
        input_data = input_data.float().to(self.device, non_blocking=True)
        label = label.float().to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        self._set_step_learning_rate()

        with self._autocast_context():
            prediction = self.model(input_data)
        loss = self._loss(prediction, label, mask)

        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=3.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.global_step += 1

        value = float(loss.detach().item())
        self.train_stf_loss.append(value)
        return prediction, value

    def valid(self, input_data, label, mask=None, teacher_pred=None):
        del teacher_pred
        self.model.eval()
        input_data = input_data.float().to(self.device, non_blocking=True)
        label = label.float().to(self.device, non_blocking=True)
        with torch.no_grad():
            with self._autocast_context():
                prediction = self.model(input_data)
            loss = self._loss(prediction, label, mask)

        value = float(loss.detach().item())
        self.valid_loss.append(value)
        return prediction, value

    def test(self, input_data):
        self.model.eval()
        with torch.no_grad():
            return self.model(input_data.float().to(self.device, non_blocking=True))

    def loss_plot(self, epoch):
        if not self.train_stf_loss or not self.valid_loss:
            raise RuntimeError("Complete training or validation loss records are required before loss_plot.")

        train_mean = float(np.mean(self.train_stf_loss))
        valid_mean = float(np.mean(self.valid_loss))
        self.train_stf_loss_all.append(train_mean)
        self.valid_loss_all.append(valid_mean)
        self.train_stf_loss.clear()
        self.valid_loss.clear()

        print(f"Epoch {epoch}: train_loss={train_mean:.7f}, valid_loss={valid_mean:.7f}")
        output_dir = Path(
            getattr(self.args, "checkpoint_dir", self.args.model_save_dir)
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / f"{self.args.model_name}_absolute_train_logs.csv"
        write_header = not log_path.exists()
        with log_path.open("a", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            if write_header:
                writer.writerow(["epoch", "train_loss", "valid_loss", "learning_rate"])
            writer.writerow([epoch, train_mean, valid_mean, self.optimizer.param_groups[0]["lr"]])

    def get_valid_loss(self):
        return self.valid_loss_all, self.model.state_dict()

    def save_checkpoint(self, checkpoint_path, epoch):
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "net_param": self.model.state_dict(),
                "epoch": int(epoch),
                "model_name": self.args.model_name,
                "prediction_mode": "absolute",
                "input_step": int(self.args.input_step),
                "predict_step": int(self.args.predict_step),
                "surface_channels": int(self.args.surface_channels),
            },
            checkpoint_path,
        )

    def _load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        mode = checkpoint.get("prediction_mode")
        if mode is not None and mode != "absolute":
            raise ValueError(f"Checkpoint prediction mode is incompatible: prediction_mode={mode}")
        state = {
            key.replace("module.", "").replace("_orig_mod.", ""): value
            for key, value in checkpoint["net_param"].items()
        }
        self.model.load_state_dict(state, strict=True)
        self.start_epoch = int(checkpoint.get("epoch", 0))
        print(f"Absolute-prediction checkpoint loaded: {checkpoint_path} (epoch={self.start_epoch})")
        return self.start_epoch

    def load_model(self, checkpoint_path):
        return self._load_checkpoint(checkpoint_path)

    def load_pretrained(self, checkpoint_path, freeze_encoder=False):
        if freeze_encoder:
            raise NotImplementedError("Encoder freezing is disabled in this experiment.")
        return self._load_checkpoint(checkpoint_path)


def initialize_weights(module):
    if isinstance(module, (nn.Linear, nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d, nn.BatchNorm3d)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)

