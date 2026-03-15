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
import torch.optim as optim
from torch.nn import MSELoss
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm
import torch.nn as nn
import pytorch_wavelets as wavelets
import torch.nn.functional as F
import math
from pytorch_wavelets import DWTForward, DWTInverse
from torchsummary import summary

# curr_path = os.getcwd()
curr_path = "../"
input_path = f"{curr_path}/data"
hr_train_input = f"{input_path}/DF2K_train_HR"
lr_train_input = f"{input_path}/DF2K_train_LR_bicubic/X2"
hr_val_input = f"{input_path}/DF2K_valid_HR"
lr_val_input = f"{input_path}/DF2K_valid_LR_bicubic/X2"

device = "cuda" if torch.cuda.is_available() else "cpu"
# best_model_path = f'{curr_path}/waveface_testg.pth'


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


# Create datasets and dataloaders
train_dataset = DIV2KDataset(lr_train_input, hr_train_input)
val_dataset = DIV2KDataset(lr_val_input, hr_val_input)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=24)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=24)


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
    def __init__(self, dwt_level=2, T=1000, wavelet="haar"):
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


# Loss Functions
def lcd_loss(model, y_t, x_0, t, noise):
    pred_noise = model(y_t, x_0, t)
    return nn.MSELoss()(pred_noise, noise)


def hfr_loss(hfr_output, y_h, y, y_ll, coeffs, wavelet="haar"):
    rec_loss = nn.MSELoss()(hfr_output, y_h)
    recon_coeffs = [
        (
            (y_ll, hfr_output[:, :3], hfr_output[:, 3:6], hfr_output[:, 6:9])
            if i == len(coeffs) - 1
            else (coeffs[i][0], *coeffs[i][1:])
        )
        for i in range(len(coeffs))
    ]
    recon_img = iwt_reconstruct(recon_coeffs, wavelet=wavelet)
    pixel_loss = nn.MSELoss()(recon_img, y)
    mean = recon_img.mean(dim=(1, 2, 3), keepdim=True)
    var = recon_img.var(dim=(1, 2, 3), keepdim=True)
    content_loss = 1 - torch.mean(
        (recon_img - mean)
        * (y - y.mean(dim=(1, 2, 3), keepdim=True))
        / (torch.sqrt(var) * torch.sqrt(y.var(dim=(1, 2, 3), keepdim=True)) + 1e-5)
    )
    return rec_loss + pixel_loss + 10 * content_loss


# Training Function
def train_waveface(train_loader, val_loader, device="cuda"):
    model = WaveFace(dwt_level=2, T=1000, wavelet="haar").to(device)
    
    print("\nModel Summary:")
    summary(model, input_size=(3, 48, 48)) 
    
    lcd_optimizer = optim.Adam(model.lcd.parameters(), lr=1e-4)
    hfr_optimizer = optim.Adam(model.hfr.parameters(), lr=1e-3)
    total_lcd_iterations = 200000
    total_hfr_iterations = 70000
    batches_per_epoch = len(train_loader)
    epochs = max(
        total_lcd_iterations // batches_per_epoch + 1,
        total_hfr_iterations // batches_per_epoch + 1,
    )
    epochs = 180

    best_psnr = 0.0
    best_ssim = 0.0

    for epoch in range(epochs):
        model.train()
        lcd_running_loss = 0.0
        hfr_running_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for batch_idx, (lr_img, hr_img) in enumerate(train_bar):
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)
            global_iter = epoch * batches_per_epoch + batch_idx

            # DWT decomposition
            hr_coeffs = dwt_decompose(hr_img, level=2, wavelet="haar")
            lr_coeffs = dwt_decompose(
                F.interpolate(
                    lr_img, size=(96, 96), mode="bilinear", align_corners=False
                ),
                level=2,
                wavelet="haar",
            )
            y_ll = hr_coeffs[-1][0]
            x_0 = lr_coeffs[-1][0]
            y_h = torch.cat(hr_coeffs[-1][1:], dim=1)

            # LCD Training
            if global_iter < total_lcd_iterations:
                lcd_optimizer.zero_grad()
                t = torch.randint(0, model.T, (lr_img.size(0),), device=device)
                noise = torch.randn_like(y_ll).to(device)
                y_t = (
                    torch.sqrt(model.alpha_bar[t])[:, None, None, None] * y_ll
                    + torch.sqrt(1 - model.alpha_bar[t])[:, None, None, None] * noise
                )
                loss_lcd = lcd_loss(model.lcd, y_t, x_0, t, noise)
                loss_lcd.backward()
                lcd_optimizer.step()
                lcd_running_loss += loss_lcd.item()

            # HFR Training
            if global_iter < total_hfr_iterations:
                hfr_optimizer.zero_grad()
                x_h = torch.cat(lr_coeffs[-1][1:], dim=1)
                hfr_output = model.hfr(x_h)
                loss_hfr = hfr_loss(
                    hfr_output, y_h, hr_img, y_ll, hr_coeffs, wavelet="haar"
                )
                loss_hfr.backward()
                hfr_optimizer.step()
                hfr_running_loss += loss_hfr.item()

                # Learning rate decay for HFR
                if global_iter in [
                    total_hfr_iterations // 3,
                    2 * total_hfr_iterations // 3,
                ]:
                    for param_group in hfr_optimizer.param_groups:
                        param_group["lr"] *= 0.1

            if batch_idx % 50 == 0:
                print(
                    f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{batches_per_epoch}, "
                    f"LCD Loss: {lcd_running_loss / (batch_idx + 1):.4f}, "
                    f'HFR Loss: {f"{hfr_running_loss / (batch_idx + 1):.4f}" if global_iter < total_hfr_iterations else "N/A"}'
                )

            train_bar.set_postfix(
                {
                    "LCD Loss": f"{loss_lcd.item():.3f}",
                    "HFR Loss": f"{loss_hfr.item():.3f}",
                }
            )

        # Validation
        model.eval()
        val_psnr = 0.0
        val_ssim = 0.0
        val_count = 0
        val_bar = tqdm(val_loader, desc="Validating", leave=False)
        with torch.no_grad():
            for lr_img, hr_img in val_bar:
                lr_img, hr_img = lr_img.to(device), hr_img.to(device)
                restored_img = model(lr_img, device=device)
                restored_np = restored_img.cpu().numpy().transpose(0, 2, 3, 1)
                hr_np = hr_img.cpu().numpy().transpose(0, 2, 3, 1)
                for i in range(restored_np.shape[0]):
                    val_psnr += psnr(hr_np[i], restored_np[i], data_range=1.0)
                    val_ssim += ssim(
                        hr_np[i], restored_np[i], channel_axis=-1, data_range=1.0
                    )
                    val_count += 1
                val_bar.set_postfix(
                    {
                        "PSNR": f"{val_psnr / val_count:.4f}",
                        "SSIM": f"{val_ssim / val_count:.4f}",
                    }
                )

        avg_psnr = val_psnr / val_count
        avg_ssim = val_ssim / val_count
        print(
            f"Epoch {epoch+1}/{epochs}, Val PSNR: {avg_psnr:.4f}, Val SSIM: {avg_ssim:.4f}"
        )

        # Save model
        psnr_improved = avg_psnr > best_psnr
        ssim_improved = avg_ssim > best_ssim

        if psnr_improved and ssim_improved:
            torch.save(model.state_dict(), "model_both.pth")
            print("Saved model_both.pth")
        elif psnr_improved:
            torch.save(model.state_dict(), "model_psnr.pth")
            print("Saved model_psnr.pth")
        elif ssim_improved:
            torch.save(model.state_dict(), "model_ssim.pth")
            print("Saved model_ssim.pth")

        # Update best scores
        best_psnr = max(best_psnr, avg_psnr)
        best_ssim = max(best_ssim, avg_ssim)

    # Save
    torch.save(model.state_dict(), "waveface_model.pth")
    return model



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using: ", device)
train_waveface(train_loader, val_loader, device=device)
