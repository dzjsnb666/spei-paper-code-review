import torch
import torch.nn as nn
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super(Mlp, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    B, H, W, C = x.shape
    window_h, window_w = window_size
    x = x.view(B, H // window_h, window_h, W // window_w, window_w, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_h, window_w, C)
    return windows


def window_reverse(windows, window_size, H, W):
    window_h, window_w = window_size
    B = int(windows.shape[0] / (H * W / window_h / window_w))
    x = windows.view(B, H // window_h, W // window_w, window_h, window_w, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super(WindowAttention, self).__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)

        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=(4, 4), shift_size=(0, 0),
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        if min(self.input_resolution) <= max(self.window_size):
            self.shift_size = (0, 0)
            self.window_size = (min(self.input_resolution[0], self.window_size[0]),
                                min(self.input_resolution[1], self.window_size[1]))

        assert 0 <= self.shift_size[0] < self.window_size[0], "shift_size[0] must be in [0, window_size[0])"
        assert 0 <= self.shift_size[1] < self.window_size[1], "shift_size[1] must be in [0, window_size[1])"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=self.window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.red = nn.Linear(2 * dim, dim)

        if any(s > 0 for s in self.shift_size):
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))

            h_slices = (
                slice(0, -self.window_size[0]),
                slice(-self.window_size[0], -self.shift_size[0]),
                slice(-self.shift_size[0], None)
            ) if self.shift_size[0] > 0 else (slice(0, None),)

            w_slices = (
                slice(0, -self.window_size[1]),
                slice(-self.window_size[1], -self.shift_size[1]),
                slice(-self.shift_size[1], None)
            ) if self.shift_size[1] > 0 else (slice(0, None),)

            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size[0] * self.window_size[1])
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x, hx=None):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        if hx is not None:
            hx = self.norm1(hx)
            x = torch.cat((x, hx), -1)
            x = self.red(x)
        x = x.view(B, H, W, C)

        if any(s > 0 for s in self.shift_size):
            shifted_x = torch.roll(x, shifts=(-self.shift_size[0], -self.shift_size[1]), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size[0] * self.window_size[1], C)

        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        attn_windows = attn_windows.view(-1, self.window_size[0], self.window_size[1], C)

        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if any(s > 0 for s in self.shift_size):
            x = torch.roll(shifted_x, shifts=(self.shift_size[0], self.shift_size[1]), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size, patch_size, window_size, in_chans, embed_dim):
        super(PatchEmbed, self).__init__()
        self.img_size = to_2tuple(img_size) if isinstance(img_size, int) else img_size
        self.patch_size = to_2tuple(patch_size) if isinstance(patch_size, int) else patch_size
        self.window_size = to_2tuple(window_size) if isinstance(window_size, int) else window_size

        H, W = self.img_size
        patch_h, patch_w = self.patch_size
        window_h, window_w = self.window_size

        padding_left = padding_right = padding_top = padding_bottom = 0

        h_total = H
        h_target = ((h_total + patch_h - 1) // patch_h)
        h_target = ((h_target + window_h - 1) // window_h) * window_h
        h_total_target = h_target * patch_h
        h_pad = h_total_target - h_total
        padding_top = h_pad // 2
        padding_bottom = h_pad - padding_top

        w_total = W
        w_target = ((w_total + patch_w - 1) // patch_w)
        w_target = ((w_target + window_w - 1) // window_w) * window_w
        w_total_target = w_target * patch_w
        w_pad = w_total_target - w_total
        padding_left = w_pad // 2
        padding_right = w_pad - padding_left

        self.pad = nn.ZeroPad2d((padding_left, padding_right, padding_top, padding_bottom))
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = nn.LayerNorm(embed_dim)

        self.padded_size = (h_total_target, w_total_target)
        self.patches_resolution = (h_target, w_target)
        self.num_patches = h_target * w_target
        self.pad_info = (padding_top, padding_bottom, padding_left, padding_right)

    def forward(self, x):
        B, C, H, W = x.shape
        if (H, W) != self.img_size:
            raise ValueError(
                f"Invalid SwinLSTM PatchEmbed spatial shape: received {(H, W)}, expected {self.img_size}."
            )
        x = self.pad(x)
        x = self.proj(x)
        B, C, Hp, Wp = x.shape

        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x


class PatchInflated(nn.Module):
    def __init__(self, img_size, patch_size, window_size, in_chans, embed_dim, pad_info):
        super(PatchInflated, self).__init__()
        self.img_size = to_2tuple(img_size) if isinstance(img_size, int) else img_size
        self.patch_size = to_2tuple(patch_size) if isinstance(patch_size, int) else patch_size

        self.pad_top, self.pad_bottom, self.pad_left, self.pad_right = pad_info

        self.proj = nn.ConvTranspose2d(
            embed_dim, in_chans,
            kernel_size=self.patch_size,
            stride=self.patch_size
        )

    def forward(self, x):
        B, L, C = x.shape
        Hp = (self.img_size[0] + self.pad_top + self.pad_bottom) // self.patch_size[0]
        Wp = (self.img_size[1] + self.pad_left + self.pad_right) // self.patch_size[1]

        x = x.view(B, Hp, Wp, C)
        x = x.permute(0, 3, 1, 2)

        x = self.proj(x)

        x = x[:, :, self.pad_top: x.size(2) - self.pad_bottom,
            self.pad_left: x.size(3) - self.pad_right]

        return x


class SwinTransformerBlocks(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm):
        super(SwinTransformerBlocks, self).__init__()
        self.layers = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=(0, 0) if (i % 2 == 0) else (window_size[0] // 2, window_size[1] // 2),
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])

    def forward(self, xt, hx):
        outputs = []
        for index, layer in enumerate(self.layers):
            if index == 0:
                x = layer(xt, hx)
                outputs.append(x)
            else:
                if index % 2 == 0:
                    x = layer(outputs[-1], xt)
                    outputs.append(x)
                if index % 2 == 1:
                    x = layer(outputs[-1], None)
                    outputs.append(x)
        return outputs[-1]


class SwinLSTMCell(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size, depth,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm):
        super(SwinLSTMCell, self).__init__()

        self.Swin = SwinTransformerBlocks(dim=dim, input_resolution=input_resolution, depth=depth,
                                          num_heads=num_heads, window_size=window_size, mlp_ratio=mlp_ratio,
                                          qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop, attn_drop=attn_drop,
                                          drop_path=drop_path, norm_layer=norm_layer)

    def forward(self, xt, hidden_states):
        if hidden_states is None:
            B, L, C = xt.shape
            hx = torch.zeros(B, L, C).to(xt.device)
            cx = torch.zeros(B, L, C).to(xt.device)
        else:
            hx, cx = hidden_states

        Ft = self.Swin(xt, hx)

        gate = torch.sigmoid(Ft)
        cell = torch.tanh(Ft)

        cy = gate * (cx + cell)
        hy = gate * torch.tanh(cy)
        hx = hy
        cx = cy

        return hx, (hx, cx)


class STconvert(nn.Module):
    def __init__(self, img_size, patch_size, window_size, in_chans, out_chans, embed_dim, depths, num_heads,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm):

        super(STconvert, self).__init__()

        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.mlp_ratio = mlp_ratio
        self.window_size = to_2tuple(window_size) if isinstance(window_size, int) else window_size

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            window_size=self.window_size,
            in_chans=in_chans,
            embed_dim=embed_dim
        )
        patches_resolution = self.patch_embed.patches_resolution

        self.PatchInflated = PatchInflated(
            img_size=img_size,
            patch_size=patch_size,
            window_size=self.window_size,
            in_chans=out_chans,
            embed_dim=embed_dim,
            pad_info=self.patch_embed.pad_info
        )

        self.layers = nn.ModuleList()

        for i_layer in range(self.num_layers):
            layer = SwinLSTMCell(
                dim=embed_dim,
                input_resolution=patches_resolution,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=self.window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=drop_path_rate,
                norm_layer=norm_layer
            )
            self.layers.append(layer)

    def forward(self, x, h):
        x = self.patch_embed(x)
        hidden_states = []

        for index, layer in enumerate(self.layers):
            x, hidden_state = layer(x, h[index] if h is not None else None)
            hidden_states.append(hidden_state)

        x = self.PatchInflated(x)
        return x, hidden_states


class SwinLSTM_Model(nn.Module):
    r""" SwinLSTM Model (Absolute SPEI Edition) """

    def __init__(self, args, img_size=(90, 180), patch_size=(2, 2), window_size=(4, 4), embed_dim=128,
                 num_heads=[4, 8], drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1):
        super(SwinLSTM_Model, self).__init__()
        self.args = args
        self.T_in = args.input_step  # 12
        self.T_out = args.predict_step  # 12
        self.depths = [2, 6]

        H, W = args.surface_lat, args.surface_lon
        img_size = (H, W)
        in_chans = args.surface_channels

        self.ST = STconvert(
            img_size=img_size,
            patch_size=patch_size,
            window_size=window_size,
            in_chans=in_chans,
            out_chans=embed_dim,
            embed_dim=embed_dim,
            depths=self.depths,
            num_heads=num_heads,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate
        )

        self.temporal_projector = nn.Conv2d(embed_dim * self.T_in, embed_dim * self.T_out, kernel_size=1)
        self.readout = nn.Conv2d(embed_dim, 1, kernel_size=1)

    def forward(self, surface):
        B, T_in, C_in, H, W = surface.shape
        expected = (
            self.T_in, self.args.surface_channels,
            self.args.surface_lat, self.args.surface_lon,
        )
        if (T_in, C_in, H, W) != expected:
            raise ValueError(
                f"Invalid SwinLSTM input shape: received {(T_in, C_in, H, W)}, expected {expected}."
            )

        states = [None] * len(self.depths)
        top_layer_history = []

        for i in range(self.T_in):
            output, states = self.ST(surface[:, i, :, :], states)
            top_layer_history.append(output)

        h_seq = torch.stack(top_layer_history, dim=2)
        h_flat = h_seq.reshape(B, -1, H, W)
        h_out_flat = self.temporal_projector(h_flat)

        h_out_seq = h_out_flat.reshape(B * self.T_out, -1, H, W)

        # Predict absolute SPEI states.
        pred_spei = self.readout(h_out_seq)
        output = pred_spei.reshape(B, self.T_out, 1, H, W)

        clip_value = getattr(self.args, "spei_output_clip", None)
        if clip_value is not None:
            output = torch.clamp(output, -float(clip_value), float(clip_value))
        return output
