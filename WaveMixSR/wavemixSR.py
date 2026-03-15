# %%
# pip install numpy einops tqdm torchsummary torchmetrics datasets pytorch-msssim albumentations matplotlib scikit-image wavemix

# %%
import torch
import torch.nn.functional as F
import numpy as np
from torch.autograd import Function

import torch.nn as nn
import functools

from math import ceil
import pywt
from tqdm import tqdm
import torch.optim as optim
import time
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch.utils.data import Dataset
import PIL.Image as Image
import torchvision.transforms as transforms

from torchsummary import summary
import torchmetrics
from datasets import load_dataset
from torchmetrics import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio

from pytorch_msssim import ssim, ms_ssim, SSIM, MS_SSIM

import os

import albumentations as A
from albumentations.pytorch import ToTensorV2
from functools import partial
import matplotlib.pyplot as plt


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(torch.cuda.get_device_properties(device))


class PairingDataset:
    def __init__(self, high_path, low_path, size_ratio=1):
        if len(os.listdir(high_path)) != len(os.listdir(low_path)):
            raise Exception("HR not same number of element with LR")
        self.hr_path = high_path
        self.lr_path = low_path
        self.length = int(len(os.listdir(self.hr_path)) * size_ratio)

    def __len__(self):
        return self.length

    def get_path_dataset(self):
        all_img_name = os.listdir(self.lr_path)
        all_img_name = all_img_name[: self.length]
        # print(all_img_name)

        hfiles = [os.path.join(self.hr_path, x.replace("x2", "")) for x in all_img_name]
        lfiles = [os.path.join(self.lr_path, x) for x in all_img_name]

        print("=" * 30)
        print(f"HR path: {self.hr_path}")
        print(f"LR path: {self.lr_path}")
        print(f"Size: {self.length}")
        print("=" * 30, "\n")
        return {
            idx: {"hr": hpath, "lr": lpath}
            for idx, (hpath, lpath) in enumerate(zip(hfiles, lfiles))
        }


class SuperResolutionDataset(Dataset):
    def __init__(
        self, dataset, transform_img=None, transform_target=None, sync_crop=True
    ):
        self.dataset = dataset
        self.transform_img = transform_img
        self.transform_target = transform_target
        self.sync_crop = sync_crop  # Whether to apply synchronized random crop

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img_path = self.dataset[idx]["lr"]
        lr_image = Image.open(img_path)

        target_path = self.dataset[idx]["hr"]
        hr_image = Image.open(target_path)

        if self.sync_crop:
            # Apply synchronized random crop
            lr_image, hr_image = apply_sync_random_crop(lr_image, hr_image)
            lr_image, hr_image = np.array(lr_image), np.array(hr_image)
            lr_image, hr_image = torch.from_numpy(lr_image).float().div(
                255.0
            ), torch.from_numpy(hr_image).float().div(255.0)
            lr_image, hr_image = lr_image.permute(2, 0, 1), hr_image.permute(2, 0, 1)

        # if self.transform_img:
        #     lr_image = self.transform_img(lr_image)

        # if self.transform_target:
        #     hr_image = self.transform_target(hr_image)

        return lr_image, hr_image


def apply_sync_random_crop(
    lr_img, hr_img, lr_crop_size=(48, 48), hr_crop_size=(96, 96)
):
    """
    Applies the same random crop to both LR and HR images.
    Assumes HR is 2x the size of LR (bicubic downscaling).
    """
    # Convert PIL images to numpy arrays (H×W×C)
    lr_img_np = np.array(lr_img)
    hr_img_np = np.array(hr_img)

    # Calculate the top-left corner for LR crop
    h, w = lr_img_np.shape[:2]
    crop_h, crop_w = lr_crop_size

    # Randomly select the top-left corner for LR crop
    top = np.random.randint(0, h - crop_h + 1)
    left = np.random.randint(0, w - crop_w + 1)

    # Crop LR image
    lr_cropped = lr_img_np[top : top + crop_h, left : left + crop_w]

    # Calculate corresponding HR crop (since HR is 2x larger)
    hr_top = top * 2
    hr_left = left * 2
    hr_crop_h, hr_crop_w = hr_crop_size

    # Crop HR image
    hr_cropped = hr_img_np[hr_top : hr_top + hr_crop_h, hr_left : hr_left + hr_crop_w]

    # Convert back to PIL
    lr_cropped_pil = Image.fromarray(lr_cropped)
    hr_cropped_pil = Image.fromarray(hr_cropped)

    return lr_cropped_pil, hr_cropped_pil


def plot_cropped_pair(lr_img, hr_img, lr_crop_size=(48, 48), hr_crop_size=(96, 96)):
    """
    Plots the LR and HR images side by side, showing the cropped region.
    """
    # Apply synchronized random crop
    lr_cropped, hr_cropped = apply_sync_random_crop(
        lr_img, hr_img, lr_crop_size, hr_crop_size
    )

    # Convert to numpy for visualization
    lr_np = np.array(lr_img)
    hr_np = np.array(hr_img)
    lr_cropped_np = np.array(lr_cropped)
    hr_cropped_np = np.array(hr_cropped)

    # Plot the original and cropped images
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    # Original LR and HR
    axes[0, 0].imshow(lr_np)
    axes[0, 0].set_title("Original LR Image")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(hr_np)
    axes[0, 1].set_title("Original HR Image")
    axes[0, 1].axis("off")

    # Cropped LR and HR
    axes[1, 0].imshow(lr_cropped_np)
    axes[1, 0].set_title("Cropped LR (48x48)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(hr_cropped_np)
    axes[1, 1].set_title("Cropped HR (96x96)")
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.show()


curr_path = os.getcwd()
input_path = f"{curr_path}/data"
print("Training dataset")
dataset_train = PairingDataset(
    f"{input_path}/DF2K_train_HR", f"{input_path}/DF2K_train_LR_bicubic/X2"
).get_path_dataset()
print("Validate dataset")
dataset_val = PairingDataset(
    f"{input_path}/DF2K_valid_HR", f"{input_path}/DF2K_valid_LR_bicubic/X2"
).get_path_dataset()

trainset = SuperResolutionDataset(dataset_train)
valset = SuperResolutionDataset(dataset_val)


print("****************** TRAINING ******************")
# import wavemix
from wavemix import Level1Waveblock


class WaveMix(nn.Module):
    def __init__(
        self,
        *,
        depth,
        mult=2,
        ff_channel=16,
        final_dim=16,
        dropout=0.0,
    ):
        super().__init__()

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                Level1Waveblock(
                    mult=mult,
                    ff_channel=ff_channel,
                    final_dim=final_dim,
                    dropout=dropout,
                )
            )

        self.expand = nn.Sequential(
            nn.ConvTranspose2d(final_dim, int(final_dim / 2), 4, stride=2, padding=1),
            nn.Conv2d(int(final_dim / 2), 3, 1),
        )

        self.conv = nn.Sequential(
            nn.Conv2d(3, int(final_dim / 2), 3, 1, 1),
            nn.Conv2d(int(final_dim / 2), final_dim, 3, 1, 1),
        )

    def forward(self, img):
        x = self.conv(img)

        for attn in self.layers:
            x = attn(x) + x

        out = self.expand(x)

        return out


# model = WaveMix(depth=4, mult=2, ff_channel=128, final_dim=128, dropout=0.5)
model = WaveMix(depth=8, mult=2, ff_channel=256, final_dim=256, dropout=0.5)
model.to(device)
print(summary(model, (3, 48, 48)))


batch_size = 8
testloader = torch.utils.data.DataLoader(
    valset,
    batch_size=batch_size * 2,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
    prefetch_factor=2,
    persistent_workers=2,
)

trainloader = torch.utils.data.DataLoader(
    trainset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=2,
    pin_memory=True,
    prefetch_factor=2,
    persistent_workers=2,
)

psnr = PeakSignalNoiseRatio().to(device)
ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

ssim_module = SSIM(data_range=255, size_average=True, channel=3)

criterion1 = nn.L1Loss()
criterion2 = nn.MSELoss()
lamda = 0.5
# scaler = torch.cuda.amp.GradScaler()
scaler = torch.amp.GradScaler("cuda")
top1 = []
traintime = []
testtime = []
counter = 0
optimizer = optim.AdamW(
    model.parameters(),
    lr=0.001,
    betas=(0.9, 0.999),
    eps=1e-08,
    weight_decay=0.01,
    amsgrad=False,
)  # Frist optimizer
epoch = 0
while counter < 100:

    t0 = time.time()
    epoch_psnr = 0
    epoch_loss = 0

    model.train()

    with tqdm(trainloader, unit="batch") as tepoch:
        tepoch.set_description(f"Epoch {epoch+1}")

        for data in tepoch:

            inputs, labels = data[0].to(device), data[1].to(device)

            # optimizer.zero_grad()
            # outputs = model(inputs)
            # data_range = outputs.max().unsqueeze(0)
            # # with torch.cuda.amp.autocast():
            # with torch.amp.autocast("cuda"):
            #     loss = 1 - ssim_module(
            #         outputs, labels
            #     )  # + criterion1(outputs, labels) + lamda*criterion2(outputs, labels)
            # scaler.scale(loss).backward()
            # scaler.step(optimizer)
            # scaler.update()

            # epoch_PSNR = psnr(outputs, labels)
            # epoch_loss += loss / len(trainloader)

            outputs = model(inputs)
            loss = criterion1(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_PSNR = psnr(outputs, labels)
            epoch_loss += loss / len(trainloader)

            tepoch.set_postfix_str(
                f" loss : {loss.item():.4f} - PSNR: {epoch_PSNR:.4f}"
            )

    PSNR = 0
    t1 = time.time()
    model.eval()
    with torch.no_grad():
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)

            PSNR += psnr(outputs, labels) / len(testloader)

    print(
        f"Epoch : {epoch+1} - PSNR: {PSNR:.2f}  - Test Time: {time.time() - t1:.0f}\n"
    )

    top1.append(PSNR)
    traintime.append(t1 - t0)
    testtime.append(time.time() - t1)
    counter += 1
    epoch += 1

    if float(PSNR) >= float(max(top1)):
        PATH = "wavemix.pth"
        torch.save(model.state_dict(), PATH)
        print(f"SAVE MODEL, TOP PSNR: {PSNR}\n")
        # counter = 0

# PATH = "wavemix.pth"
# model.load_state_dict(torch.load(PATH))
# optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)  # Second Optimizer

# for epoch in range(1):  # loop over the dataset multiple times
#     t0 = time.time()
#     epoch_psnr = 0
#     epoch_loss = 0
#     running_loss = 0.0

#     model.train()

#     with tqdm(trainloader, unit="batch") as tepoch:
#         tepoch.set_description(f"Epoch {epoch+1}")

#         for data in tepoch:

#             inputs, labels = data[0].to(device), data[1].to(device)
#             optimizer.zero_grad()
#             outputs = model(inputs)
#             with torch.cuda.amp.autocast():
#                 loss = 1 - ssim_module(
#                     outputs, labels
#                 )  # + criterion1(outputs, labels) + lamda*criterion2(outputs, labels)
#             scaler.scale(loss).backward()
#             scaler.step(optimizer)
#             scaler.update()

#             epoch_PSNR = psnr(outputs, labels)
#             epoch_loss += loss / len(trainloader)
#             tepoch.set_postfix_str(f" loss : {epoch_loss:.4f} - PSNR: {epoch_PSNR:.4f}")

#     t1 = time.time()
#     model.eval()
#     PSNR = 0
#     with torch.no_grad():
#         for data in testloader:
#             images, labels = data[0].to(device), data[1].to(device)
#             outputs = model(images)

#             PSNR += psnr(outputs, labels) / len(testloader)

#     print(
#         f"Epoch : {epoch+1} - PSNR: {PSNR:.2f}  - Test Time: {time.time() - t1:.0f}\n"
#     )

#     top1.append(PSNR)
#     traintime.append(t1 - t0)
#     testtime.append(time.time() - t1)

#     if float(PSNR) >= float(max(top1)):
#         PATH = "wavemix.pth"
#         print(f"SAVE MODEL, TOP PSNR: {PSNR}")
#         torch.save(model.state_dict(), PATH)

print("Finished Training")
model.load_state_dict(torch.load(PATH))
SSIM = 0

with torch.no_grad():
    for data in testloader:
        images, labels = data[0].to(device), data[1].to(device)
        outputs = model(images)

        SSIM += float(ssim(outputs, labels)) / len(testloader)

print(
    f"Top PSNR : {max(top1):.2f} -Top SSIM : {SSIM:.4f} - Train Time: {min(traintime):.0f} -Test Time: {min(testtime):.0f}\n"
)
