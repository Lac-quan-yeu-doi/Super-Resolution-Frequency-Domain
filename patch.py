import torch
from tqdm import tqdm


class ImagePatchGeneration(object):
    @staticmethod
    def patch(image: torch.Tensor, patch_size: list | tuple, stride: list | tuple):
        """
        Input:\\
           - image (torch.Tensor): input image with shape [C, H, W].\\
           - patch_size (list|tuple): the size of the patch (patch_height, patch_width).\\
           - stride (list|tuple): the stride step (stride_height, stride_width).
        
        Return:\\
           - output_patch (torch.Tensor): the output after patch generation with shape [N, C, patch_height, path_width] where N is the number of patches.
        """
        # Get input image shape
        image_h, image_w = image.shape[-2:]

        # If image size smaller than patch size --> no patch generation
        # otherwise --> patch generation
        # For height value
        if patch_size[0] >= image_h:
            h_idx_list = [0]
            patch_h = image_h
        else:
            h_idx_list = list(range(0, image_h - patch_size[0], stride[0])) + [
                image_h - patch_size[0]
            ]
            patch_h = patch_size[0]
        # For width value
        if patch_size[1] >= image_w:
            w_idx_list = [0]
            patch_w = image_w
        else:
            w_idx_list = list(range(0, image_w - patch_size[1], stride[1])) + [
                image_w - patch_size[1]
            ]
            patch_w = patch_size[1]

        # Patch generation
        patch_image = []
        for h_idx in tqdm(h_idx_list, desc="Patching"):
            for w_idx in w_idx_list:
                patch_image.append(
                    image[..., h_idx : h_idx + patch_h, w_idx : w_idx + patch_w].clone()
                )
        patch_image = torch.stack(patch_image, dim=0)

        return patch_image

    @staticmethod
    def unpatch(
        patch_image: torch.Tensor,
        patch_size: list | tuple,
        stride: list | tuple,
        output_size: list | tuple,
        scale=1.0,
    ):
        """
        Input:\\
           - patch_image (torch.Tensor): input image with shape [N, C, H, W]where N is the number of patches.\\
           - patch_size (list|tuple): the size of the patch (patch_height, patch_width).\\
           - stride (list|tuple): the stride step (stride_height, stride_width).\\
           - output_size (list|tuple): the size of output image (C, out_height, out_width).\\
           - scale (int): the scale value. Notice that output_size//input_size==scale. Default: 1.0
        
        Return:\\
           - output_image (torch.Tensor): the output after unpatch process with shape [C, out_height, out_width].
        """
        # Get the shape of image before patch generation
        original_h, original_w = output_size[1] // scale, output_size[2] // scale

        # If original image size smaller than patch size --> no patch generation
        # otherwise --> patch generation
        # For height value
        if patch_size[0] >= original_h:
            h_idx_list = [0]
        else:
            h_idx_list = list(range(0, original_h - patch_size[0], stride[0])) + [
                original_h - patch_size[0]
            ]
        # For width value
        if patch_size[1] >= original_w:
            w_idx_list = [0]
        else:
            w_idx_list = list(range(0, original_w - patch_size[1], stride[1])) + [
                original_w - patch_size[1]
            ]

        # Generate tensor container
        E = torch.zeros(output_size).to(patch_image)  # for image (entity) value
        W = torch.zeros(output_size).to(
            patch_image
        )  # for weight (of each entity) value

        # Unpatch process
        idx = 0
        for h_idx in tqdm(h_idx_list, desc="Reconstructing"):
            for w_idx in w_idx_list:
                patch = patch_image[idx]
                patch_mask = torch.ones_like(patch)
                E[
                    ...,
                    h_idx * scale : (h_idx + patch_size[0]) * scale,
                    w_idx * scale : (w_idx + patch_size[1]) * scale,
                ].add_(patch)
                W[
                    ...,
                    h_idx * scale : (h_idx + patch_size[0]) * scale,
                    w_idx * scale : (w_idx + patch_size[1]) * scale,
                ].add_(patch_mask)
                idx += 1

        # If all the entity cannot cover all the size of output image --> missing patch or wrong index list generation.
        try:
            output_image = E.div_(W)
            return output_image
        except:
            print(
                "Cannot unpatch! Please check the number of patches, patch_size, stride, output_size and scale."
            )
            return None
