import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse


# # org
# class WaveFace(nn.Module):
#     def __init__(self, scale_factor=2):
#         super(WaveFace, self).__init__()
#         self.scale_factor = scale_factor
        
#         # Wavelet transform
#         self.dwt = wavelets.DWTForward(J=1, wave='haar', mode='zero')
        
#         # Low-frequency path (LL band)Training
#         self.ll_path = nn.Sequential(
#             nn.Conv2d(3, 64, 3, padding=1),
#             nn.ReLU(),
#             nn.Conv2d(64, 64, 3, padding=1),
#             nn.ReLU()
#         )
        
#         # High-frequency path (processes all bands together)
#         self.hf_path = nn.Sequential(
#             nn.Conv2d(9, 64, 3, padding=1),  # 3 channels × 3 bands = 9
#             nn.ReLU(),
#             nn.Conv2d(64, 64, 3, padding=1),
#             nn.ReLU()
#         )
        
#         # Fusion and upscaling
#         self.fusion = nn.Sequential(
#             nn.Conv2d(128, 256, 3, padding=1),  # 64 (LL) + 64 (HF) = 128
#             nn.PixelShuffle(scale_factor),
#             nn.Conv2d(256//(scale_factor**2), 3, 3, padding=1)
#         )
    
#     def forward(self, x):
#         # Input shape: [B, 3, H, W]
#         # print("x: ", x.shape)
        
#         # Wavelet decomposition
#         ll, hf = self.dwt(x)  # ll: [B, 3, H//2, W//2], hf: List[[B, 3, H//2, W//2, 3]]
        
#         # Process low frequencies
#         ll_out = self.ll_path(ll)  # [B, 64, H//2, W//2]
#         # print("ll_out", ll_out.shape)
        
#         # Process high frequencies
#         # Reshape HF components: [B, 3, H//2, W//2, 3] -> [B, 9, H//2, W//2]
#         hf_reshaped = hf[0].permute(0, 1, 4, 2, 3).reshape(ll_out.size(0), -1, ll_out.size(2), ll_out.size(3))
#         hf_out = self.hf_path(hf_reshaped)  # [B, 64, H//2, W//2]
        
#         # Combine features
#         combined = torch.cat([ll_out, hf_out], dim=1)  # [B, 128, H//2, W//2]
#         # print("combine: ", combined.shape)
        
#         # Upscale
#         out = self.fusion(combined)  # [B, 3, H*scale, W*scale]
#         out = F.interpolate(out, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        
#         # Residual connection
#         base = F.interpolate(x, scale_factor=self.scale_factor, mode='bicubic')
#         # print("base: ", base.shape, out.shape)
#         return out + base
#         # return out

# New
def dwt_decompose(img, level=2, wavelet="haar"):
    dwt = DWTForward(J=level, wave=wavelet, mode="zero").to(img.device)
    coeffs = dwt(img)
    low = coeffs[0]
    highs = coeffs[1]
    result = []
    for i in range(level):
        high = highs[i]
        cH, cV, cD = high[:, :, 0], high[:, :, 1], high[:, :, 2]
        if i == level - 1:
            result.append((low, cH, cV, cD))
        else:
            result.append((None, cH, cV, cD))
    return result

def iwt_reconstruct(coeffs, wavelet="haar"):
    iwt = DWTInverse(wave=wavelet, mode="zero").to(
        coeffs[-1][0].device if coeffs[-1][0] is not None else coeffs[-1][1].device
    )
    low = coeffs[-1][0]
    highs = []
    for i in range(len(coeffs)):
        cH, cV, cD = coeffs[i][1], coeffs[i][2], coeffs[i][3]
        high = torch.stack([cH, cV, cD], dim=2)
        highs.append(high)
    img = iwt((low, highs))
    return img

# U-Net for Diffusion Model (LCD)
class UNetDiffusion(nn.Module):
    def __init__(self, in_channels=6, out_channels=3):
        super(UNetDiffusion, self).__init__()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
            )

        self.enc1 = conv_block(in_channels, 32)
        self.enc2 = conv_block(32, 64)
        self.pool = nn.MaxPool2d(2, 2)
        self.middle = conv_block(64, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = conv_block(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = conv_block(64, 32)
        self.out = nn.Conv2d(32, out_channels, 1)
        self.time_emb = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, out_channels)
        )

    def forward(self, x_t, x_0, t):
        x = torch.cat([x_t, x_0], dim=1)
        t_emb = self.time_emb(t.view(-1, 1).float()).view(-1, 3, 1, 1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        m = self.middle(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(m), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out = self.out(d1) + t_emb
        return out


# U-shaped Network for HFR
class UNetHFR(nn.Module):
    def __init__(self, in_channels=9, out_channels=9):
        super(UNetHFR, self).__init__()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
            )

        self.enc1 = conv_block(in_channels, 32)
        self.enc2 = conv_block(32, 64)
        self.pool = nn.MaxPool2d(2, 2)
        self.middle = conv_block(64, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = conv_block(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = conv_block(64, 32)
        self.fusion = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 1),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(32, out_channels, 1)

    def forward(self, x_h):
        e1 = self.enc1(x_h)
        e2 = self.enc2(self.pool(e1))
        m = self.middle(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(m), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        f = self.fusion(d1)
        out = self.out(f) + x_h
        return out


# WaveFace Model
class WaveFace(nn.Module):
    def __init__(self, dwt_level=2, T=1000, wavelet="haar", device='cpu'):
        super(WaveFace, self).__init__()
        self.dwt_level = dwt_level
        self.T = T
        self.wavelet = wavelet
        self.lcd = UNetDiffusion()
        self.hfr = UNetHFR()
        self.beta = torch.linspace(0.0001, 0.02, T, device=device)
        self.alpha = (1 - self.beta).to(device)
        self.alpha_bar = torch.cumprod(self.alpha, dim=0).to(device)

    def forward(self, lq_img, device="cuda"):
        self.lcd.to(device)
        self.hfr.to(device)
        lq_img = lq_img.to(device)
        self.beta = self.beta.to(device)
        self.alpha = self.alpha.to(device)
        self.alpha_bar = self.alpha_bar.to(device)
        lq_img = F.interpolate(
            lq_img, size=(96, 96), mode="bilinear", align_corners=False
        )
        coeffs = dwt_decompose(lq_img, level=self.dwt_level, wavelet=self.wavelet)
        x_0 = coeffs[-1][0]
        x_h = torch.cat(coeffs[-1][1:], dim=1)
        y_t = torch.randn_like(x_0).to(device)
        for t in range(self.T - 1, -1, -1):
            t_tensor = torch.full((lq_img.size(0),), t, device=device)
            noise_pred = self.lcd(y_t, x_0, t_tensor)
            y_t = (1 / torch.sqrt(self.alpha[t])) * (
                y_t - (self.beta[t] / torch.sqrt(1 - self.alpha_bar[t])) * noise_pred
            ) + torch.sqrt(self.beta[t]) * torch.randn_like(y_t)
        y_ll = y_t
        x_h_restored = self.hfr(x_h)
        highs = []
        for i in range(self.dwt_level):
            if i == self.dwt_level - 1:
                cH, cV, cD = (
                    x_h_restored[:, :3],
                    x_h_restored[:, 3:6],
                    x_h_restored[:, 6:9],
                )
                high = torch.stack([cH, cV, cD], dim=2)
            else:
                cH = torch.zeros_like(coeffs[i][1]).to(device)
                cV = torch.zeros_like(coeffs[i][2]).to(device)
                cD = torch.zeros_like(coeffs[i][3]).to(device)
                high = torch.stack([cH, cV, cD], dim=2)
            highs.append(high)
        restored_img = iwt_reconstruct(
            [
                (
                    (
                        coeffs[i][0]
                        if coeffs[i][0] is not None
                        else torch.zeros_like(coeffs[i][1])
                    ),
                    *coeffs[i][1:],
                )
                for i in range(self.dwt_level)
            ],
            wavelet=self.wavelet,
        )
        return restored_img.clamp(0, 1)



