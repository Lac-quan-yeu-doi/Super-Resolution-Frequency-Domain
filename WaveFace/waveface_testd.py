import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


from torch.utils.data import Dataset
import cv2
import os
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.nn import MSELoss
from skimage.metrics import peak_signal_noise_ratio as psnr
from tqdm import tqdm
import torch.nn as nn
import pytorch_wavelets as wavelets
import torch.nn.functional as F
import math
from pytorch_wavelets import DWTForward, DWTInverse
from torchsummary import summary


curr_path = os.getcwd()
# curr_path = "../"
input_path = f"{curr_path}/data"
hr_train_input = f"{input_path}/DF2K_train_HR"
lr_train_input = f"{input_path}/DF2K_train_LR_bicubic/X2"
hr_val_input = f"{input_path}/DF2K_valid_HR"
lr_val_input = f"{input_path}/DF2K_valid_LR_bicubic/X2"

# device = 'cuda' if torch.cuda.is_available() else 'cpu'
# best_model_path = f'{curr_path}/waveface_best.pth'

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DIV2KDataset(Dataset):
    def __init__(self, lr_dir, hr_dir, patch_size=48, scale=2, debug=False):
        self.lr_dir = lr_dir
        self.hr_dir = hr_dir
        self.scale = scale
        self.patch_size = patch_size
        self.debug = debug
        self.files = sorted(os.listdir(lr_dir))  # Ensure matching LR/HR pairs

        # Transform for normalization and tensor conversion
        self.transform = A.Compose(
            [A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]), ToTensorV2()]
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        lr_path = os.path.join(self.lr_dir, self.files[idx])
        hr_path = os.path.join(self.hr_dir, self.files[idx].replace("x2", ""))

        # Read images
        lr = cv2.imread(lr_path)
        hr = cv2.imread(hr_path)

        # Convert to RGB
        lr = cv2.cvtColor(lr, cv2.COLOR_BGR2RGB)
        hr = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB)

        # Get random crop coordinates for LR
        H, W = lr.shape[:2]
        x_lr = np.random.randint(0, H - self.patch_size)
        y_lr = np.random.randint(0, W - self.patch_size)

        # Calculate corresponding HR
        # coordinates
        x_hr = x_lr * self.scale
        y_hr = y_lr * self.scale
        hr_patch_size = self.patch_size * self.scale

        # Crop both images
        lr_crop = lr[x_lr : x_lr + self.patch_size, y_lr : y_lr + self.patch_size]
        hr_crop = hr[
            x_lr * self.scale : (x_lr + self.patch_size) * self.scale,
            y_lr * self.scale : (y_lr + self.patch_size) * self.scale,
        ]

        if self.debug and idx == 0:  # Only print for first sample
            self._print_crop_info(lr, hr, x_lr, y_lr, x_hr, y_hr)
            self._visualize_crops(lr_crop, hr_crop)

        # Apply transforms
        lr_crop = self.transform(image=lr_crop)["image"]
        hr_crop = self.transform(image=hr_crop)["image"]

        return lr_crop, hr_crop

    def _print_crop_info(self, lr_img, hr_img, x_lr, y_lr, x_hr, y_hr):
        print("\n=== Crop Information ===")
        print(f"LR image size: {lr_img.shape}")
        print(f"HR image size: {hr_img.shape}")
        print(
            f"LR crop position: (x={x_lr}, y={y_lr}), size: {self.patch_size}x{self.patch_size}"
        )
        print(
            f"HR crop position: (x={x_hr}, y={y_hr}), size: {self.patch_size*self.scale}x{self.patch_size*self.scale}"
        )
        print("=======================\n")

    def _visualize_crops(self, lr_crop, hr_crop):
        plt.figure(figsize=(12, 6))

        plt.subplot(1, 2, 1)
        plt.imshow(lr_crop)
        plt.title(f"LR Crop\n{lr_crop.shape[:2]} size")

        plt.subplot(1, 2, 2)
        plt.imshow(hr_crop)
        plt.title(f"HR Crop\n{hr_crop.shape[:2]} size")

        plt.tight_layout()
        plt.show()


# DWT and IWT Functions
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
                nn.GroupNorm(32, out_c),
                nn.SiLU(),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.GroupNorm(32, out_c),
                nn.SiLU(),
            )

        # self.enc1 = conv_block(in_channels, 64)
        # self.enc2 = conv_block(64, 128)
        # self.pool = nn.MaxPool2d(2, 2)
        # self.middle = conv_block(128, 256)
        # self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        # self.dec2 = conv_block(256, 128)
        # self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        # self.dec1 = conv_block(128, 64)
        # self.out = nn.Conv2d(64, out_channels, 1)
        # self.time_emb = nn.Sequential(
        #     nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, out_channels)
        # )

        self.enc1 = conv_block(in_channels, 32)  # Reduced from 64 → 32
        self.enc2 = conv_block(32, 64)  # Reduced from 128 → 64
        self.pool = nn.MaxPool2d(2, 2)
        self.middle = conv_block(64, 128)  # Reduced from 256 → 128
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = conv_block(128, 64)  # Skip connection doubles channels
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = conv_block(64, 32)  # Skip connection doubles channels
        self.out = nn.Conv2d(32, out_channels, 1)
        self.time_emb = nn.Sequential(
            nn.Linear(1, 64),  # Reduced from 128 → 64
            nn.SiLU(),
            nn.Linear(64, out_channels),
        )

    def forward(self, x_t, x_0, t):
        x = torch.cat([x_t, x_0], dim=1)
        t_emb = self.time_emb(t.view(-1, 1).float()).view(
            -1, self.time_emb[-1].out_features, 1, 1
        )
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
                nn.GroupNorm(32, out_c),
                nn.SiLU(),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.GroupNorm(32, out_c),
                nn.SiLU(),
            )

        # self.enc1 = conv_block(in_channels, 64)
        # self.enc2 = conv_block(64, 128)
        # self.pool = nn.MaxPool2d(2, 2)
        # self.middle = conv_block(128, 256)
        # self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        # self.dec2 = conv_block(256, 128)
        # self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        # self.dec1 = conv_block(128, 64)
        # self.out = nn.Conv2d(64, out_channels, 1)

        self.enc1 = conv_block(in_channels, 32)  # Reduced from 64 → 32
        self.enc2 = conv_block(32, 64)  # Reduced from 128 → 64
        self.pool = nn.MaxPool2d(2, 2)
        self.middle = conv_block(64, 128)  # Reduced from 256 → 128
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = conv_block(128, 64)  # Skip connection doubles channels
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = conv_block(64, 32)  # Skip connection doubles channels
        self.out = nn.Conv2d(32, out_channels, 1)

    def forward(self, x_h):
        e1 = self.enc1(x_h)
        e2 = self.enc2(self.pool(e1))
        m = self.middle(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(m), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1) + x_h


# WaveFace Model
class WaveFace(nn.Module):
    def __init__(self, dwt_level=2, T=100, wavelet="haar"):
        super(WaveFace, self).__init__()
        self.dwt_level = dwt_level
        self.T = T
        self.wavelet = wavelet
        self.lcd = UNetDiffusion().to(device)
        self.hfr = UNetHFR().to(device)
        self.register_buffer("beta", torch.linspace(0.0001, 0.02, T))
        self.register_buffer("alpha", 1 - self.beta)
        self.register_buffer("alpha_bar", torch.cumprod(self.alpha, dim=0))

    def forward(self, lq_img):
        # Input: [B,3,48,48]
        lq_img = F.interpolate(
            lq_img, size=(96, 96), mode="bilinear", align_corners=False
        )
        coeffs = dwt_decompose(lq_img, level=self.dwt_level, wavelet=self.wavelet)
        x_0 = coeffs[-1][0]
        x_h = torch.cat(coeffs[-1][1:], dim=1)

        # Diffusion process
        # y_t = torch.randn_like(x_0)
        # for t in range(self.T - 1, -1, -1):
        #     t_tensor = torch.full((lq_img.size(0),), t, device=device)
        #     noise_pred = self.lcd(y_t, x_0, t_tensor)
        #     y_t = (1 / torch.sqrt(self.alpha[t])) * (
        #         y_t - (self.beta[t] / torch.sqrt(1 - self.alpha_bar[t])) * noise_pred
        #     ) + torch.sqrt(self.beta[t]) * torch.randn_like(y_t)
        
        y_t = torch.randn_like(x_0)
        for t in range(self.T - 1, -1, -1):
            t_tensor = torch.full((lq_img.size(0),), t, device=device)
            noise_pred = self.lcd(y_t, x_0, t_tensor)
            
            # Main denoising step
            y_t = (1 / torch.sqrt(self.alpha[t])) * (
                y_t - (self.beta[t] / torch.sqrt(1 - self.alpha_bar[t])) * noise_pred
            )
            # if t > 0:   
            #     y_t += torch.sqrt(self.beta[t]) * torch.randn_like(y_t)

        # HF restoration
        x_h_restored = self.hfr(x_h)

        # Reconstruct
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
                high = torch.stack(coeffs[i][1:], dim=2)
            highs.append(high)

        restored_img = iwt_reconstruct(
            [
                (
                    y_t if i == self.dwt_level - 1 else coeffs[i][0],
                    *[highs[i][:, :, j] for j in range(3)],
                )
                for i in range(self.dwt_level)
            ],
            wavelet=self.wavelet,
        )
        return restored_img.clamp(0, 1)


# Train function
def train_waveface(train_loader, val_loader, epochs=100):
    model = WaveFace().to(device)
    optimizer = optim.RAdam(
        [
            {"params": model.lcd.parameters(), "lr": 1e-2},
            {"params": model.hfr.parameters(), "lr": 1e-2},
        ]
    )

    best_psnr = 0.0
    best_model_path = "waveface_test.pth"

    for epoch in range(epochs):
        model.train()
        train_bar = tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{epochs}: ", leave=False
        )
        for lr, hr in train_bar:
            lr, hr = lr.to(device), hr.to(device)

            # Forward pass
            sr = model(lr)
            loss = F.l1_loss(sr, hr)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_bar.set_postfix({"Loss:": f"{loss.item():.4f}"})

        # Validation
        model.eval()
        val_psnr = 0.0
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc="Validating: ", leave=False)
            for lr, hr in val_bar:
                lr, hr = lr.to(device), hr.to(device)
                sr = model(lr)
                curr_psnr = psnr(hr.cpu().numpy(), sr.cpu().numpy(), data_range=1.0)
                val_psnr += curr_psnr

                val_bar.set_postfix({"PSNR:": f"{curr_psnr:.4f}"})

        avg_val_psnr = val_psnr / len(val_loader)
        print(f"Epoch {epoch+1}, PSNR: {avg_val_psnr:.2f}dB")

        # Save model if PSNR improves
        if avg_val_psnr > best_psnr:
            best_psnr = avg_val_psnr
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved new best model with PSNR: {best_psnr:.2f}dB")

    print(f"Training complete. Best PSNR: {best_psnr:.2f}dB")
    return model


# Initialize and train
# Create datasets and dataloaders
train_dataset = DIV2KDataset(lr_train_input, hr_train_input)
val_dataset = DIV2KDataset(lr_val_input, hr_val_input)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

model = WaveFace().to(device)
print("\nModel Summary:")
summary(model, input_size=(3, 48, 48))

model = train_waveface(train_loader, val_loader)
