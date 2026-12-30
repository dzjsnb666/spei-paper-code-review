import torch
from torch import nn
import torch.nn.functional as F

class PatchEmbedding(nn.Module):
    """
    3D Image to Patch Embedding.

    Args:
        img_size (tuple[int]): Image size.
        patch_size (tuple[int]): Patch token size.
        in_chans (int): Number of input image channels.
        embed_dim(int): Number of projection output channels.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, patch_size, in_chans, embed_dim):
        super().__init__()
        # Day of year for the input data.
        # self.congfigs = configs
        self.embed_dim = embed_dim
        # self.img_size = img_size
        # step, height, width = img_size
        # l_patch_size, h_patch_size, w_patch_size = patch_size
        # padding_left = padding_right = padding_top = padding_bottom = padding_front = padding_back = 0
        #
        # l_remainder = step % l_patch_size
        # h_remainder = height % h_patch_size
        # w_remainder = width % w_patch_size
        #
        # if l_remainder:
        #     l_pad = l_patch_size - l_remainder
        #     padding_front = l_pad // 2
        #     padding_back = l_pad - padding_front
        # if h_remainder:
        #     h_pad = h_patch_size - h_remainder
        #     padding_top = h_pad // 2
        #     padding_bottom = h_pad - padding_top
        # if w_remainder:
        #     w_pad = w_patch_size - w_remainder
        #     padding_left = w_pad // 2
        #     padding_right = w_pad - padding_left

        # self.pad = nn.ZeroPad3d(
        #     (padding_left, padding_right, padding_top, padding_bottom, padding_front, padding_back)
        # )
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=(patch_size[0],patch_size[1],patch_size[2]), stride=(patch_size[0],patch_size[1],patch_size[2]))


        self.norm = nn.GroupNorm(16, embed_dim)
        self.act = nn.SiLU()



    def forward(self,  x: torch.Tensor):

        B, C, L, H, W = x.shape
        # assert L == self.img_size[0] and H == self.img_size[1] and W == self.img_size[2], \
        #     f"Input image size ({L}*{H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]}*{self.img_size[2]})."
        # x = self.pad(x)

        x = self.proj(x)
        x = self.norm(x)
        x = self.act(x)
        return x


# class PatchEmbed3D(nn.Module):
#     """
#     3D Image to Patch Embedding.
#
#     Args:
#         img_size (tuple[int]): Image size.
#         patch_size (tuple[int]): Patch token size.
#         in_chans (int): Number of input image channels.
#         embed_dim(int): Number of projection output channels.
#         norm_layer (nn.Module, optional): Normalization layer. Default: None
#     """
#
#     def __init__(self, img_size, patch_size, in_chans, embed_dim):
#         super().__init__()
#         self.img_size = img_size
#         level, height, width = img_size
#         l_patch_size, h_patch_size, w_patch_size = patch_size
#         padding_left = padding_right = padding_top = padding_bottom = padding_front = padding_back = 0
#
#         l_remainder = level % l_patch_size
#         h_remainder = height % l_patch_size
#         w_remainder = width % w_patch_size
#
#         if l_remainder:
#             l_pad = l_patch_size - l_remainder
#             padding_front = l_pad // 2
#             padding_back = l_pad - padding_front
#         if h_remainder:
#             h_pad = h_patch_size - h_remainder
#             padding_top = h_pad // 2
#             padding_bottom = h_pad - padding_top
#         if w_remainder:
#             w_pad = w_patch_size - w_remainder
#             padding_left = w_pad // 2
#             padding_right = w_pad - padding_left
#
#         self.pad = nn.ZeroPad3d(
#             (padding_left, padding_right, padding_top, padding_bottom, padding_front, padding_back)
#         )
#         self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
#
#         self.norm = nn.GroupNorm(8, embed_dim)
#
#     def forward(self, x: torch.Tensor):
#         B, C, L, H, W = x.shape
#         assert L == self.img_size[0] and H == self.img_size[1] and W == self.img_size[2], \
#             f"Input image size ({L}*{H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]}*{self.img_size[2]})."
#         x = self.pad(x)
#         x = self.proj(x)
#         x = self.norm(x)
#         return x