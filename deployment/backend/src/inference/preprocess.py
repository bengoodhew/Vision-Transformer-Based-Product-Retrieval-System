"""Preprocess website uploads the same way as ABO validation and catalogue images."""

import torch
from PIL import ImageOps
from torchvision.transforms import v2


# Keep the normalization used by the trained encoder, including the 0.299 std.
_transform = v2.Compose([
    v2.Resize(256, antialias=True),
    v2.CenterCrop((224, 224)),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.299, 0.224, 0.225]),
])


def imageToTensor(image):
    """Convert a PIL upload to a single 1 x 3 x 224 x 224 model input."""
    image = ImageOps.exif_transpose(image)
    if image.mode != "RGB":
        image = image.convert("RGB")

    # The ABO loader keeps OpenCV's BGR order. Reverse channels before normalization.
    bgr = v2.functional.to_image(image).flip(0)
    return _transform(bgr).unsqueeze(0)