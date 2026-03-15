import torch
import torch.nn as nn

import torch
import torch.nn as nn
import torch.fft
from torch.fft import fft2, ifft2

class NonLocalAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.query = nn.Conv2d(channels, channels // 8, 1)
        self.key = nn.Conv2d(channels, channels // 8, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.query(x).view(B, -1, H * W)  # (B, C/8, N)
        k = self.key(x).view(B, -1, H * W)  # (B, C/8, N)
        v = self.value(x).view(B, C, H * W)  # (B, C, N)

        attn = torch.bmm(q.permute(0, 2, 1), k)  # (B, N, N)
        attn = torch.softmax(attn, dim=-1)

        out = torch.bmm(v, attn).view(B, C, H, W)
        return self.gamma * out + x

class FourierTransform(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pre_conv = nn.Conv2d(channels, channels, 1)
        self.conv_real = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv_imag = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        # self.leakyReLU = nn.LeakyReLU()
        self.post_conv = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        x = self.pre_conv(x)

        # FFT
        x_fft = torch.fft.rfft2(x, norm="ortho")

        # Split real and imaginary parts
        x_real = x_fft.real
        x_imag = x_fft.imag

        x_real = self.conv_real(x_real)
        x_imag = self.conv_imag(x_imag)

        # x_real = self.leakyReLU(x_real)
        # x_imag = self.leakyReLU(x_imag)

        # Recombine
        x_fft_processed = torch.complex(x_real, x_imag)

        # Inverse FFT
        x_ifft = torch.fft.irfft2(x_fft_processed, s=x.shape[-2:], norm="ortho")

        # Post-processing
        return self.post_conv(x_ifft)

class NLFFCBlock(nn.Module):
    def __init__(self, channels, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        c_g = int(channels * alpha)
        c_l = channels - c_g

        # Local branches
        self.local_to_local = nn.Sequential(
            nn.Conv2d(c_l, c_l, kernel_size=3, padding=1),
            # nn.LeakyReLU()
        )
        self.global_to_local = nn.Sequential(
            nn.Conv2d(c_g, c_l, kernel_size=3, padding=1),
            # nn.LeakyReLU()
        )

        # Global branches
        self.local_to_global = nn.Sequential(
            nn.Conv2d(c_l, c_g, kernel_size=1), NonLocalAttention(c_g)
        )
        self.global_to_global = FourierTransform(c_g)

        self.out_conv = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        residual = x
        B, C, H, W = x.shape
        c_g = int(C * self.alpha)
        c_l = C - c_g

        x_l, x_g = x[:, :c_l], x[:, c_l:]

        y_l = self.local_to_local(x_l) + self.global_to_local(x_g)
        y_g = self.local_to_global(x_l) + self.global_to_global(x_g)

        out = torch.cat([y_l, y_g], dim=1)
        out = self.out_conv(out)
        return out + residual

class SimpleNLFFCNet(nn.Module):
    def __init__(self, in_channels=3, num_blocks=16, base_channels=64, upscale=2):
        super().__init__()
        self.entry = nn.Conv2d(in_channels, base_channels, 3, 1, 1)
        self.blocks = nn.Sequential(
            *[NLFFCBlock(base_channels) for _ in range(num_blocks)]
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * (upscale**2), 3, 1, 1),
            nn.PixelShuffle(upscale),
            nn.Conv2d(base_channels, in_channels, 3, 1, 1),
        )

    def forward(self, x):
        x = self.entry(x)
        x = self.blocks(x)
        x = self.upsample(x)
        return x
