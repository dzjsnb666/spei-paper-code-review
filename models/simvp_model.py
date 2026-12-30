

import torch
from torch import nn

from openstl.modules import ConvSC, ConvNeXtSubBlock, ConvMixerSubBlock, GASubBlock, gInception_ST, HorNetSubBlock, MLPMixerSubBlock, MogaSubBlock, PoolFormerSubBlock, SwinSubBlock, UniformerSubBlock, VANSubBlock, ViTSubBlock, TAUSubBlock

class SimVP_Model(nn.Module):
    """Improved SimVP used in the manuscript and Supplementary Figure S34.

    Inputs have shape [B,12,5,90,180] and outputs [B,12,1,90,180].
    The encoder retains 64 channels at full resolution, then downsamples
    to 45 x 90. Six gSTA-based translator modules map folded channels
    through 768 -> 256 -> 768, with projections after the first and last
    gSTA blocks. Restore time before the latent Conv3D temporal module.
    A separate temporal module processes the full-resolution skip features.
    The decoder upsamples, adds the skip, applies a 64-channel ConvSC,
    then uses a separate one-channel readout. ConvSC and GASubBlock are
    supplied by OpenSTL. Constructor defaults specify the paper configuration.
    """
    def __init__(self, args, causal_mask=None, hid_S=64, hid_T=256, N_S=2, N_T=6, model_type='gSTA',
                 mlp_ratio=8., drop=0.0, drop_path=0.1, spatio_kernel_enc=3,
                 spatio_kernel_dec=3, act_inplace=True, **kwargs):
        super(SimVP_Model, self).__init__()

        self.args = args
        self.T_in = args.input_step      # 12
        self.T_out = args.predict_step   # 12
        self.surface_channels = 1
        self.input_channels = args.surface_channels

        H, W = args.surface_lat, args.surface_lon
        H_down, W_down = int(H / 2 ** (N_S / 2)), int(W / 2 ** (N_S / 2))

        # 1. Spatial encoder.
        self.enc = Encoder(self.input_channels, hid_S, N_S, spatio_kernel_enc, act_inplace=False)

        # 2. Latent spatiotemporal translator.
        self.hid = MidMetaNet(self.T_in * hid_S, hid_T, N_T,
                              input_resolution=(H_down, W_down), model_type=model_type,
                              mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)

        # 3. Conv3D temporal mapper that preserves the spatial grid.
        # Map the translator output sequence to twelve future steps.
        self.temporal_conv = nn.Sequential(
            nn.Conv3d(hid_S, hid_S, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(hid_S),
            nn.GELU()
        )

        # 4. Separate Conv3D temporal mapper for skip features.
        self.skip_temporal_conv = nn.Sequential(
            nn.Conv3d(hid_S, hid_S, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(hid_S),
            nn.GELU()
        )

        # 5. Spatial decoder for absolute-state prediction.
        self.dec = Decoder(hid_S, self.surface_channels, N_S, spatio_kernel_dec, act_inplace=False)

        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv2d)):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, surface):
        B, T_in, C, H, W = surface.shape
        expected = (
            self.T_in, self.input_channels,
            self.args.surface_lat, self.args.surface_lon,
        )
        if (T_in, C, H, W) != expected:
            raise ValueError(
                f"Invalid SimVP input shape: received {(T_in, C, H, W)}, expected {expected}."
            )
        if self.T_in != self.T_out:
            raise ValueError(
                "This SimVP temporal mapping requires input_step == predict_step."
            )

        # 1. Spatial encoding.
        x = surface.reshape(B * T_in, C, H, W)
        embed, skip = self.enc(x)
        _, C_hid, H_feat, W_feat = embed.shape

        # 2. Latent spatiotemporal translation.
        z_5d = embed.reshape(B, T_in, C_hid, H_feat, W_feat)
        z_hid_5d = self.hid(z_5d)

        # 3. Temporal mapping: (B,C_hid,T_in,H,W) to (B,C_hid,T_out,H,W).
        z_3d = z_hid_5d.permute(0, 2, 1, 3, 4).contiguous()
        z_out_3d = self.temporal_conv(z_3d)
        hid_out = z_out_3d.permute(0, 2, 1, 3, 4).reshape(B * self.T_out, C_hid, H_feat, W_feat)

        # 4. Temporal mapping of skip features.
        if isinstance(skip, torch.Tensor):
            _, C_skip, H_skip, W_skip = skip.shape
            skip_5d = skip.reshape(B, T_in, C_skip, H_skip, W_skip)
            skip_3d = skip_5d.permute(0, 2, 1, 3, 4).contiguous()
            skip_mapped_3d = self.skip_temporal_conv(skip_3d)
            skip_final = skip_mapped_3d.permute(0, 2, 1, 3, 4).reshape(B * self.T_out, C_skip, H_skip, W_skip)
        else:
            skip_final = None

        # 5. Decode absolute SPEI predictions.
        pred_spei = self.dec(hid_out, skip_final)
        Y = pred_spei.reshape(B, self.T_out, 1, H, W)

        clip_value = getattr(self.args, "spei_output_clip", None)
        if clip_value is not None:
            Y = torch.clamp(Y, -float(clip_value), float(clip_value))

        return Y

# Shared model components.
def sampling_generator(N, reverse=False):
    samplings = [False, True] * (N // 2)
    if reverse: return list(reversed(samplings[:N]))
    else: return samplings[:N]

class Encoder(nn.Module):
    def __init__(self, C_in, C_hid, N_S, spatio_kernel, act_inplace=True):
        samplings = sampling_generator(N_S)
        super(Encoder, self).__init__()
        self.enc = nn.Sequential(
            ConvSC(C_in, C_hid, spatio_kernel, downsampling=samplings[0], act_inplace=act_inplace),
            *[ConvSC(C_hid, C_hid, spatio_kernel, downsampling=s, act_inplace=act_inplace) for s in samplings[1:]]
        )
    def forward(self, x):
        enc1 = self.enc[0](x)
        latent = enc1
        for i in range(1, len(self.enc)):
            latent = self.enc[i](latent)
        return latent, enc1

class Decoder(nn.Module):
    def __init__(self, C_hid, C_out, N_S, spatio_kernel, act_inplace=True):
        samplings = sampling_generator(N_S, reverse=True)
        super(Decoder, self).__init__()
        self.dec = nn.Sequential(
            *[ConvSC(C_hid, C_hid, spatio_kernel, upsampling=s, act_inplace=act_inplace) for s in samplings[:-1]],
            ConvSC(C_hid, C_hid, spatio_kernel, upsampling=samplings[-1], act_inplace=act_inplace)
        )
        self.readout = nn.Conv2d(C_hid, C_out, 1)
    def forward(self, hid, enc1=None):
        for i in range(0, len(self.dec)-1):
            hid = self.dec[i](hid)
        if enc1 is not None:
            hid = self.dec[-1](hid + enc1)
        else:
            hid = self.dec[-1](hid)
        Y = self.readout(hid)
        return Y

class MetaBlock(nn.Module):
    def __init__(self, in_channels, out_channels, input_resolution=None, model_type=None,
                 mlp_ratio=8., drop=0.0, drop_path=0.0, layer_i=0):
        super(MetaBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        model_type = model_type.lower() if model_type is not None else 'gsta'

        if model_type == 'gsta':
            self.block = GASubBlock(in_channels, kernel_size=21, mlp_ratio=mlp_ratio,
                                    drop=drop, drop_path=drop_path, act_layer=nn.GELU)
        else:
            self.block = GASubBlock(in_channels, kernel_size=21, mlp_ratio=mlp_ratio,
                                    drop=drop, drop_path=drop_path, act_layer=nn.GELU)

        if in_channels != out_channels:
            self.reduction = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        z = self.block(x)
        if self.in_channels != self.out_channels:
            z = self.reduction(z)
        return z

class MidMetaNet(nn.Module):
    def __init__(self, channel_in, channel_hid, N2, input_resolution=None, model_type=None,
                 mlp_ratio=4., drop=0.0, drop_path=0.1):
        super(MidMetaNet, self).__init__()
        assert N2 >= 2 and mlp_ratio > 1
        self.N2 = N2
        dpr = [x.item() for x in torch.linspace(1e-2, drop_path, self.N2)]

        enc_layers = [MetaBlock(channel_in, channel_hid, input_resolution, model_type,
                                mlp_ratio, drop, drop_path=dpr[0], layer_i=0)]
        for i in range(1, N2-1):
            enc_layers.append(MetaBlock(channel_hid, channel_hid, input_resolution, model_type,
                                        mlp_ratio, drop, drop_path=dpr[i], layer_i=i))
        enc_layers.append(MetaBlock(channel_hid, channel_in, input_resolution, model_type,
                                    mlp_ratio, drop, drop_path=drop_path, layer_i=N2-1))
        self.enc = nn.Sequential(*enc_layers)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T*C, H, W)
        z = x
        for i in range(self.N2):
            z = self.enc[i](z)
        y = z.reshape(B, T, C, H, W)
        return y
