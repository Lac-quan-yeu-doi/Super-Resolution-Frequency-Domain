import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchmetrics.image.psnr import PeakSignalNoiseRatio
from torchvision.utils import save_image

from torchvision import transforms
from glob import glob
from PIL import Image, ImageDraw
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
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
        self.leakyReLU = nn.LeakyReLU()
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



# Dataset paths
curr_path = os.getcwd()
input_path = f"{curr_path}/data"
hr_train_input = f"{input_path}/DF2K_train_HR"
lr_train_input = f"{input_path}/DF2K_train_LR_bicubic/X2"
hr_val_input = f"{input_path}/DF2K_valid_HR"
lr_val_input = f"{input_path}/DF2K_valid_LR_bicubic/X2"

# Configuration
SCALE_FACTOR = 2
LR_PATCH_SIZE = 48  # Will be resized to 96x96 for model input
HR_PATCH_SIZE = LR_PATCH_SIZE * SCALE_FACTOR
BATCH_SIZE = 8
EPOCHS = 100
MODEL_SAVE_PATH = f"{curr_path}/nlfcc_simple.pth"
SAMPLE_IMAGE_PATH = "sample_image.png"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using: ", device)


# Dataset Class
class SRDataset(Dataset):
    def __init__(
        self, hr_dir, lr_dir, lr_patch_size=48, scale_factor=2, display_sample=False
    ):
        self.hr_paths = sorted(glob(os.path.join(hr_dir, "*.png")))
        self.lr_paths = sorted(glob(os.path.join(lr_dir, "*.png")))
        self.lr_patch_size = lr_patch_size
        self.hr_patch_size = lr_patch_size * scale_factor
        self.scale_factor = scale_factor
        self.display_sample = display_sample
        self.transform = transforms.ToTensor()

        assert len(self.hr_paths) == len(
            self.lr_paths
        ), "HR and LR image counts don't match"

        if display_sample:
            self.display_sample_pair(0)

    def __len__(self):
        return len(self.hr_paths)

    def __getitem__(self, idx):
        lr_img = Image.open(self.lr_paths[idx]).convert("RGB")
        hr_img = Image.open(self.hr_paths[idx]).convert("RGB")

        lr_w, lr_h = lr_img.size
        hr_w, hr_h = hr_img.size

        # Random crop position in LR space
        lr_x = np.random.randint(0, lr_w - self.lr_patch_size)
        lr_y = np.random.randint(0, lr_h - self.lr_patch_size)

        # Corresponding HR crop position
        hr_x = lr_x * self.scale_factor
        hr_y = lr_y * self.scale_factor

        # Extract patches
        lr_patch = lr_img.crop(
            (lr_x, lr_y, lr_x + self.lr_patch_size, lr_y + self.lr_patch_size)
        )
        hr_patch = hr_img.crop(
            (hr_x, hr_y, hr_x + self.hr_patch_size, hr_y + self.hr_patch_size)
        )

        # Convert to tensors and normalize
        lr_tensor = self.transform(lr_patch)
        hr_tensor = self.transform(hr_patch)

        # # Resize LR to match HR dimensions
        # lr_resized = F.interpolate(lr_tensor.unsqueeze(0),
        #                          size=(self.hr_patch_size, self.hr_patch_size),
        #                          mode='bicubic').squeeze(0)

        return lr_tensor, hr_tensor

    def display_sample_pair(self, idx):
        lr_img = Image.open(self.lr_paths[idx]).convert("RGB")
        hr_img = Image.open(self.hr_paths[idx]).convert("RGB")

        lr_w, lr_h = lr_img.size
        hr_w, hr_h = hr_img.size

        # Calculate crop positions
        lr_x = np.random.randint(0, lr_w - self.lr_patch_size)
        lr_y = np.random.randint(0, lr_h - self.lr_patch_size)
        hr_x = lr_x * self.scale_factor
        hr_y = lr_y * self.scale_factor

        # Extract patches
        lr_patch = lr_img.crop(
            (lr_x, lr_y, lr_x + self.lr_patch_size, lr_y + self.lr_patch_size)
        )
        hr_patch = hr_img.crop(
            (hr_x, hr_y, hr_x + self.hr_patch_size, hr_y + self.hr_patch_size)
        )

        # Draw rectangles on the original images
        lr_img_draw = lr_img.copy()
        hr_img_draw = hr_img.copy()
        draw_lr = ImageDraw.Draw(lr_img_draw)
        draw_hr = ImageDraw.Draw(hr_img_draw)

        draw_lr.rectangle(
            [lr_x, lr_y, lr_x + self.lr_patch_size, lr_y + self.lr_patch_size],
            outline="red",
            width=5,
        )
        draw_hr.rectangle(
            [hr_x, hr_y, hr_x + self.hr_patch_size, hr_y + self.hr_patch_size],
            outline="red",
            width=10,
        )

        # Display
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))

        axes[0, 0].imshow(lr_img_draw)
        axes[0, 0].set_title(f"Original LR (with crop box)\nShape: {lr_img.size}")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(lr_patch)
        axes[0, 1].set_title(f"LR Crop\nSize: {lr_patch.size}")
        axes[0, 1].axis("off")

        axes[1, 0].imshow(hr_img_draw)
        axes[1, 0].set_title(f"Original HR (with crop box)\nShape: {hr_img.size}")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(hr_patch)
        axes[1, 1].set_title(f"HR Crop\nSize: {hr_patch.size}")
        axes[1, 1].axis("off")

        plt.tight_layout()
        plt.show()

        print(f"Crop positions - LR: ({lr_x},{lr_y}), HR: ({hr_x},{hr_y})")
        print(
            f"Scale factor verification: HR position should be {self.scale_factor}x LR position"
        )



# Initialize device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# Dataset
train_dataset = SRDataset(hr_train_input, lr_train_input, display_sample=False)
val_dataset = SRDataset(hr_val_input, lr_val_input, display_sample=False)
train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# Model
model = SimpleNLFFCNet(upscale=SCALE_FACTOR).to(device)

# Loss and Optimizer
criterion = nn.L1Loss()
optimizer = optim.AdamW(
    model.parameters(),
    lr=0.001,
    betas=(0.9, 0.999),
    eps=1e-08,
    weight_decay=0.01,
    amsgrad=False,
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.8, patience=5, verbose=False
)
prev_lr = optimizer.param_groups[0]["lr"]

# PSNR Metric
psnr_metric = PeakSignalNoiseRatio().to(device)

# Training Loop
best_psnr = 0.0

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)
    for lr, hr in train_bar:
        lr, hr = lr.to(device), hr.to(device)

        sr = model(lr)
        loss = criterion(sr, hr)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        train_bar.set_postfix({"Loss": f"{loss.item():.4f}"})

    avg_train_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{EPOCHS}], Train Loss: {avg_train_loss:.4f}")

    # Validation
    model.eval()
    total_psnr = 0.0

    with torch.no_grad():
        val_bar = tqdm(val_loader, desc="Validating", leave=False)
        for lr, hr in val_bar:
            lr, hr = lr.to(device), hr.to(device)
            sr = model(lr)
            sr = torch.clamp(sr, 0.0, 1.0)  # Clamp output

            psnr = psnr_metric(sr, hr)
            total_psnr += psnr.item()
            val_bar.set_postfix({"PSNR": f"{psnr:.4f} dB"})

    avg_psnr = total_psnr / len(val_loader)
    print(f"Validation PSNR: {avg_psnr:.2f} dB")

    # Save model if PSNR improves
    if avg_psnr > best_psnr:
        best_psnr = avg_psnr
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"Model saved to {MODEL_SAVE_PATH} (PSNR: {best_psnr:.2f} dB)")

    # # Scheduler
    # scheduler.step(avg_psnr)
    # current_lr = optimizer.param_groups[0]["lr"]
    # if current_lr != prev_lr:
    #     print(f"Learning rate changed from {prev_lr:.6f} to {current_lr:.6f}")
    #     prev_lr = current_lr


# # model = SimpleNLFFCNet(upscale=2)
# model = model.cpu()

# # Generate a fake low-resolution image
# # lr_image = torch.randn(1, 3, 64, 64)
# lr_image = val_dataset[0][1]
# lr_image = lr_image.unsqueeze(0)


# with torch.no_grad():
#     sr_image = model(lr_image)


# # Convert tensor to numpy image (clipping and permuting)
# def tensor_to_img(img_tensor):
#     img_tensor = img_tensor.squeeze(0).cpu().detach()
#     img_tensor = img_tensor.permute(1, 2, 0)  # CHW -> HWC
#     img_np = img_tensor.numpy()
#     img_np = np.clip((img_np - img_np.min()) / (img_np.max() - img_np.min()), 0, 1)
#     return img_np


# lr_np = tensor_to_img(lr_image)
# sr_np = tensor_to_img(sr_image)

# # Plot both images side-by-side
# plt.figure(figsize=(10, 5))
# plt.subplot(1, 2, 1)
# plt.imshow(lr_np)
# plt.title("Low-Resolution Input")
# plt.axis("off")

# plt.subplot(1, 2, 2)
# plt.imshow(sr_np)
# plt.title("Super-Resolved Output")
# plt.axis("off")

# plt.tight_layout()
# plt.show()

