import zipfile
import os
from PIL import Image
from PIL import Image
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from torchvision.transforms import ToTensor, ToPILImage
from patch import ImagePatchGeneration
from NLFCC.nlfccmodel import SimpleNLFFCNet
from WaveFace.wavefacemodel import WaveFace
from WaveMixSR.wavemixmodel import WaveMix


def super_resolve_image(
    model, lr_image, patch_size=(48, 48), stride=(24, 24), scale=2, device="cpu"
):
    """
    Process a low-resolution image through the model to get a high-resolution version.

    Args:
        model: Your trained WaveMix model
        lr_image: Low-resolution input image (PIL Image or tensor [C,H,W])
        patch_size: Size of patches to process
        stride: Stride for patch extraction
        scale: Super-resolution scale factor

    Returns:
        High-resolution image as a tensor [C, H*scale, W*scale]
    """
    # Convert PIL Image to tensor if needed
    if not isinstance(lr_image, torch.Tensor):
        lr_image = ToTensor()(lr_image)

    # Move to device and add batch dimension if needed
    if len(lr_image.shape) == 3:
        lr_image = lr_image.unsqueeze(0).to(device)

    # Generate patches from low-res image
    patches = ImagePatchGeneration.patch(lr_image.squeeze(0), patch_size, stride)

    # Process each patch through the model
    hr_patches = []
    with torch.no_grad():
        for patch in tqdm(patches, desc="Inferencing"):
            # Add batch dimension and process
            output = model(patch.unsqueeze(0).to(device))
            hr_patches.append(output.squeeze(0).cpu())

    # Stack all high-res patches
    hr_patches = torch.stack(hr_patches, dim=0)

    # Calculate output size (scale up original dimensions)
    original_size = lr_image.shape[-2:]
    output_size = (
        lr_image.shape[1],
        original_size[0] * scale,
        original_size[1] * scale,
    )

    # Reconstruct the high-res image from patches
    hr_image = ImagePatchGeneration.unpatch(
        hr_patches,
        patch_size=(
            patch_size[0] * scale,
            patch_size[1] * scale,
        ),  # Patches are now larger
        stride=(stride[0] * scale, stride[1] * scale),
        output_size=output_size,
        scale=1,
    )

    tensor_img = hr_image.permute(1, 2, 0).numpy()  # [C, H, W] → [H, W, C]
    pil_image = Image.fromarray((tensor_img * 255).astype(np.uint8))

    return pil_image


# Paths
zip_path = "resized_images.zip"
extract_folder = "P_unzipped_images"
output_folder = "P_processed_images"

with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall()
os.rename("resized_images", extract_folder)

os.makedirs(output_folder, exist_ok=True)

print("Unzip complete.")

device = "cuda" if torch.cuda.is_available() else "cpu"
model_path = "WaveMixSR/wavemix.pth"
model = WaveMix(depth=8, mult=2, ff_channel=256, final_dim=256, dropout=0.5).to(device)
model.load_state_dict(torch.load(model_path, map_location=torch.device(device)))
model.eval()

for i, filename in enumerate(
    tqdm(sorted(os.listdir(extract_folder)), desc="Processing", leave=False)
):
    if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif")):
        input_path = os.path.join(extract_folder, filename)
        output_path = os.path.join(output_folder, filename)

        with Image.open(input_path) as img:
            result = super_resolve_image(model, img, device=device)
            result.save(output_path)

print("Processing complete.")
