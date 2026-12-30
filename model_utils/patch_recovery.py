import torch
from torch import nn

class PatchRecovery(nn.Module):
    """
    Input: [B,D,T,Hp,Wp], as used by ConvLSTM and Transformer representations.
    Output: [B,C,T,H,W].
    """

    def __init__(self, patch_size=1, embed_dim=128, out_channels=1):
        super().__init__()
        self.patch_size = patch_size
        self.out_channels = out_channels

        if patch_size == 1:
            # Keep the existing spatial resolution.
            self.proj = nn.Conv3d(embed_dim, out_channels, kernel_size=1)

            self.refine = nn.Conv3d(
                out_channels, out_channels,
                kernel_size=(1, 3, 3),
                padding=(0, 1, 1)
            )

        elif patch_size == 2:
            # PixelShuffle upsamples by a factor of two.
            self.proj = nn.Conv3d(
                embed_dim,
                out_channels * 4,   # 2×2 = 4
                kernel_size=1
            )
            self.shuffle = nn.PixelShuffle(2)

            self.refine = nn.Conv3d(
                out_channels, out_channels,
                kernel_size=(1, 3, 3),
                padding=(0, 1, 1)
            )

        else:
            # Use the existing recovery method for patch sizes of at least four.
            self.proj = nn.ConvTranspose3d(
                embed_dim, 32,
                kernel_size=(1, patch_size, patch_size),
                stride=(1, patch_size, patch_size)
            )
            self.refine = nn.Conv3d(
                32, out_channels,
                kernel_size=(1, 3, 3),
                padding=(0, 1, 1)
            )

    def forward(self, x):
        """
        x: [B, D, T, Hp, Wp]
        """
        if self.patch_size == 2:
            x = self.proj(x)           # [B, 4C, T, H/2, W/2]
            B, C4, T, H, W = x.shape
            x = x.permute(0, 2, 1, 3, 4).reshape(B*T, C4, H, W)
            x = self.shuffle(x)        # [B*T, C, H*2, W*2]
            x = x.reshape(B, T, self.out_channels, H*2, W*2).permute(0, 2, 1, 3, 4)

        else:
            x = self.proj(x)

        x = self.refine(x)
        return x