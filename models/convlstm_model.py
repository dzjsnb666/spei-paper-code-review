import torch
import torch.nn as nn

from model_layers import ConvLSTMCell
from model_utils.patch_embed import PatchEmbedding
from model_utils.patch_recovery import PatchRecovery


class ConvLSTM_Model_Absolute(nn.Module):
    r"""ConvLSTM for absolute SPEI prediction with parallel, non-autoregressive output."""

    def __init__(self, args, causal_mask=None, num_layers=4, num_hidden=[128, 128, 128, 128],
                 filter_size=5, stride=1, patch_size=(1, 2, 2), layer_norm=0):
        super(ConvLSTM_Model_Absolute, self).__init__()

        self.causal_mask = causal_mask
        self.patch_size = patch_size
        self.img_size = (args.surface_lat, args.surface_lon)
        self.args = args
        self.frame_channel = args.surface_channels
        self.num_layers = num_layers
        self.num_hidden = num_hidden

        self.T_in = args.input_step  # 12
        self.T_out = args.predict_step  # 12

        self.patch_embed = PatchEmbedding(patch_size=patch_size, in_chans=self.frame_channel,
                                          embed_dim=self.num_hidden[0])

        cell_list = []
        H, W = args.surface_lat, args.surface_lon
        height = H // patch_size[1]
        width = W // patch_size[2]

        for i in range(num_layers):
            in_channel = num_hidden[0] if i == 0 else num_hidden[i - 1]
            cell_list.append(
                ConvLSTMCell(in_channel, num_hidden[i], height, width, filter_size, stride, layer_norm)
            )
        self.cell_list = nn.ModuleList(cell_list)

        # Temporal mapping for parallel, non-autoregressive prediction.
        self.temporal_projector = nn.Conv2d(self.T_in * num_hidden[-1],
                                            self.T_out * num_hidden[-1],
                                            kernel_size=1)

        self.patch_recovery = PatchRecovery(patch_size=patch_size[1],
                                            embed_dim=num_hidden[-1],
                                            out_channels=1)

        # Use Xavier uniform initialization.
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, surface):
        device = surface.device
        B, T_in, C, H, W = surface.shape
        if (T_in, C, H, W) != (
            self.T_in, self.frame_channel, self.img_size[0], self.img_size[1]
        ):
            raise ValueError(
                "Invalid input shape for the absolute-prediction ConvLSTM:"
                f"received {(T_in, C, H, W)}, expected"
                f"{(self.T_in, self.frame_channel, *self.img_size)}"
            )

        # Use absolute-state output.

        frames = self.patch_embed(surface.permute(0, 2, 1, 3, 4))
        height = frames.shape[3]
        width = frames.shape[4]

        h_t = []
        c_t = []
        for i in range(self.num_layers):
            zeros = torch.zeros([B, self.num_hidden[i], height, width], device=device)
            h_t.append(zeros)
            c_t.append(zeros)

        top_layer_history = []
        for t in range(self.T_in):
            x = frames[:, :, t]

            h_t[0], c_t[0] = self.cell_list[0](x, h_t[0], c_t[0])
            for i in range(1, self.num_layers):
                h_t[i], c_t[i] = self.cell_list[i](h_t[i - 1], h_t[i], c_t[i])

            top_layer_history.append(h_t[-1])

        h_seq = torch.stack(top_layer_history, dim=2)
        h_flat = h_seq.reshape(B, self.num_hidden[-1] * self.T_in, height, width)

        # Map features to the future spatiotemporal sequence.
        h_out_flat = self.temporal_projector(h_flat)
        h_out_seq = h_out_flat.reshape(B, self.num_hidden[-1], self.T_out, height, width)

        # Decode absolute SPEI values.
        pred_spei = self.patch_recovery(h_out_seq)
        spei_out = pred_spei.permute(0, 2, 1, 3, 4).contiguous()

        clip_value = getattr(self.args, "spei_output_clip", None)
        if clip_value is not None:
            spei_out = torch.clamp(spei_out, -float(clip_value), float(clip_value))
        return spei_out
