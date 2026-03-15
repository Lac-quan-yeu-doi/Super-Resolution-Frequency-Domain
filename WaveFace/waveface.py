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
from torchmetrics.image.psnr import PeakSignalNoiseRatio
from tqdm import tqdm
import torch.nn as nn
import pytorch_wavelets as wavelets
import torch.nn.functional as F

BATCH_SIZE = 8
curr_path = os.getcwd()
input_path = f"{curr_path}/data"
hr_train_input = f"{input_path}/DF2K_train_HR"
lr_train_input = f"{input_path}/DF2K_train_LR_bicubic/X2"
hr_val_input = f"{input_path}/DF2K_valid_HR"
lr_val_input = f"{input_path}/DF2K_valid_LR_bicubic/X2"

device = "cuda" if torch.cuda.is_available() else "cpu"
best_model_path = f"{curr_path}/waveface_best.pth"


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


class WaveFace(nn.Module):
    def __init__(self, scale_factor=2):
        super(WaveFace, self).__init__()
        self.scale_factor = scale_factor

        # Wavelet transform
        self.dwt = wavelets.DWTForward(J=1, wave="haar", mode="zero")

        # Low-frequency path (LL band)Training
        self.ll_path = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
        )

        # High-frequency path (processes all bands together)
        self.hf_path = nn.Sequential(
            nn.Conv2d(9, 64, 3, padding=1),  # 3 channels × 3 bands = 9
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
        )

        # Fusion and upscaling
        self.fusion = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),  # 64 (LL) + 64 (HF) = 128
            nn.PixelShuffle(scale_factor),
            nn.Conv2d(256 // (scale_factor**2), 3, 3, padding=1),
        )

    def forward(self, x):
        # Input shape: [B, 3, H, W]
        # print("x: ", x.shape)

        # Wavelet decomposition
        ll, hf = self.dwt(x)  # ll: [B, 3, H//2, W//2], hf: List[[B, 3, H//2, W//2, 3]]

        # Process low frequencies
        ll_out = self.ll_path(ll)  # [B, 64, H//2, W//2]
        # print("ll_out", ll_out.shape)

        # Process high frequencies
        # Reshape HF components: [B, 3, H//2, W//2, 3] -> [B, 9, H//2, W//2]
        hf_reshaped = (
            hf[0]
            .permute(0, 1, 4, 2, 3)
            .reshape(ll_out.size(0), -1, ll_out.size(2), ll_out.size(3))
        )
        hf_out = self.hf_path(hf_reshaped)  # [B, 64, H//2, W//2]

        # Combine features
        combined = torch.cat([ll_out, hf_out], dim=1)  # [B, 128, H//2, W//2]
        # print("combine: ", combined.shape)

        # Upscale
        out = self.fusion(combined)
        out = F.interpolate(
            out, scale_factor=self.scale_factor, mode="bilinear", align_corners=False
        )

        # # Residual connection
        base = F.interpolate(x, scale_factor=self.scale_factor, mode="bicubic")
        # # print("base: ", base.shape, out.shape)
        return out + base
        # return out


# Create datasets and dataloaders
train_dataset = DIV2KDataset(lr_train_input, hr_train_input)
val_dataset = DIV2KDataset(lr_val_input, hr_val_input)
train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4
)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using: ", device)
model = WaveFace(scale_factor=2).to(device)
criterion = nn.L1Loss()
optimizer = AdamW(
    model.parameters(),
    lr=0.001,
    betas=(0.9, 0.999),
    eps=1e-08,
    weight_decay=0.01,
    amsgrad=False,
)
epochs = 100

# Training Loop
psnr_metric = PeakSignalNoiseRatio().to(device)
best_psnr = 0.0

for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0

    train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False)
    for lr, hr in train_bar:
        lr, hr = lr.to(device), hr.to(device)

        optimizer.zero_grad()
        sr = model(lr)
        loss = criterion(sr, hr)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

        train_bar.set_postfix({"Loss": f"{loss.item():.4f}"})

    # Validation
    model.eval()
    val_psnr = []
    with torch.no_grad():
        val_bar = tqdm(val_loader, desc="Validating", leave=False)
        for lr, hr in val_bar:
            lr, hr = lr.to(device), hr.to(device)
            sr = model(lr).clamp(0, 1)

            # # Convert to numpy for PSNR calculation
            # sr_np = sr.squeeze().permute(1, 2, 0).cpu().numpy()
            # hr_np = hr.squeeze().permute(1, 2, 0).cpu().numpy()

            val_psnr.append(psnr_metric(sr, hr).item())

            val_bar.set_postfix({"PSNR": f" {val_psnr[-1]:.4f} dB"})

    avg_psnr = np.mean(val_psnr)
    print(
        f"Epoch {epoch+1}, Loss: {epoch_loss/len(train_loader):.4f}, PSNR: {avg_psnr:.2f} dB"
    )

    # Save best model
    if avg_psnr > best_psnr:
        best_psnr = avg_psnr
        torch.save(model.state_dict(), best_model_path)
        print(f"Saved new best model (PSNR: {best_psnr:.2f} dB)")
