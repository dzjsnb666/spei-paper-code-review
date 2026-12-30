import torch
import torch.nn as nn
from model_utils.patch_embed import PatchEmbedding
from model_utils.patch_recovery import PatchRecovery
from model_layers import SpatioTemporalLSTMCell


class PredRNN_Model_Absolute(nn.Module):
    r"""PredRNN Model (Absolute Prediction Edition)"""

    def __init__(self, args, causal_mask=None, num_layers=4, num_hidden=[128, 128, 128, 128], filter_size=5, stride=1,
                 patch_size=(1, 2, 2), layer_norm=0):
        super(PredRNN_Model_Absolute, self).__init__()
        self.causal_mask = causal_mask
        self.patch_size = patch_size
        H, W = args.surface_lat, args.surface_lon
        self.img_size = (H, W)
        self.args = args
        self.frame_channel = args.surface_channels
        self.num_layers = num_layers
        self.num_hidden = num_hidden
        self.T_in = args.input_step
        self.T_out = args.predict_step

        self.patch_embed = PatchEmbedding(patch_size=patch_size, in_chans=self.frame_channel, embed_dim=self.num_hidden[0])
        self.patch_recovery = PatchRecovery(patch_size=patch_size[1], embed_dim=num_hidden[-1], out_channels=1)

        cell_list = []
        height = H // patch_size[1]
        width = W // patch_size[2]

        for i in range(num_layers):
            in_channel = num_hidden[0] if i == 0 else num_hidden[i - 1]
            cell_list.append(
                SpatioTemporalLSTMCell(in_channel, num_hidden[i], height, width, filter_size, stride, layer_norm))
        self.cell_list = nn.ModuleList(cell_list)

        self.temporal_projector = nn.Conv2d(num_hidden[-1] * self.T_in, num_hidden[-1] * self.T_out, kernel_size=1)

        # Standard weight initialization.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, surface):
        device = surface.device
        B, T, C, H, W = surface.shape
        if (T, C, H, W) != (
            self.T_in, self.frame_channel, self.img_size[0], self.img_size[1]
        ):
            raise ValueError(
                "Invalid input shape for the absolute-prediction PredRNN:"
                f"received {(T, C, H, W)}, expected"
                f"{(self.T_in, self.frame_channel, *self.img_size)}"
            )
        frames = self.patch_embed(surface.permute(0, 2, 1, 3, 4))

        batch = frames.shape[0]
        height = frames.shape[3]
        width = frames.shape[4]

        h_t, c_t = [], []
        for i in range(self.num_layers):
            zeros = torch.zeros([batch, self.num_hidden[i], height, width], device=device)
            h_t.append(zeros)
            c_t.append(zeros)

        memory = torch.zeros([batch, self.num_hidden[0], height, width], device=device)
        top_layer_history = []

        for t in range(self.args.input_step):
            net = frames[:, :, t]
            h_t[0], c_t[0], memory = self.cell_list[0](net, h_t[0], c_t[0], memory)

            for i in range(1, self.num_layers):
                h_t[i], c_t[i], memory = self.cell_list[i](h_t[i - 1], h_t[i], c_t[i], memory)

            top_layer_history.append(h_t[-1])

        h_seq = torch.stack(top_layer_history, dim=2)
        h_flat = h_seq.reshape(B, self.num_hidden[-1] * self.T_in, height, width)
        h_out_flat = self.temporal_projector(h_flat)
        h_out_seq = h_out_flat.reshape(B, self.num_hidden[-1], self.T_out, height, width)

        # Direct absolute-state output with an optional clipping constraint.
        pred_spei_all = self.patch_recovery(h_out_seq)
        output = pred_spei_all.permute(0, 2, 1, 3, 4).contiguous()

        clip_value = getattr(self.args, "spei_output_clip", None)
        if clip_value is not None:
            output = torch.clamp(output, -float(clip_value), float(clip_value))
        return output
