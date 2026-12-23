import os
from PIL import Image
from torchvision import transforms
import gc
import numpy as np
import torch

# Jiang–Kelly–Xiu / our paper painter sizes: (H, W)
PAPER_IMAGE_SIZE = {5: (32, 15), 20: (64, 60), 60: (96, 180)}


def binarize(tensor, threshold=0.05):
    return (tensor > threshold).float()


def getImageTransform(lookbackDays):
    if lookbackDays not in [5, 20, 60]: raise Exception(f"lookbackDays must be 5, 20, or 60, but got {lookbackDays}")
    resizer = (32, 15)
    if lookbackDays == 20:
        resizer = (64, 60)
    if lookbackDays == 60:
        resizer = (96, 180)
    imageTransform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(resizer),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: binarize(x))
    ])
    return imageTransform


def transformOneImage(lookbackDays: int, fileName: str, chartsFolderPath: str, fileExtension: str = ".png",) -> list:
    imageTransform = getImageTransform(lookbackDays)
    fileNameWithExtension = f"{fileName}{fileExtension}"
    if fileNameWithExtension.endswith(fileExtension) == False: 
        raise Exception(f"File {fileNameWithExtension} is not a {fileExtension} file")
    
    fullPath = os.path.join(chartsFolderPath, fileNameWithExtension)
    
    try:
        with Image.open(fullPath) as image:
            vectorImage = imageTransform(image)
            vectorImage = vectorImage * 255
            return vectorImage
    finally:
        gc.collect()  # Force garbage collection after processing


def transformOnePaperImage(
    lookbackDays: int,
    fileName: str,
    chartsFolderPath: str,
    fileExtension: str = ".png",
):
    """
    Load a paper-faithful chart already painted at exact H×W.
    No LANCZOS resize — only grayscale + hard binarize.
    Returns torch tensor shaped (1, H, W) with values in {0, 255}.
    """
    if lookbackDays not in PAPER_IMAGE_SIZE:
        raise Exception(f"lookbackDays must be 5, 20, or 60, but got {lookbackDays}")
    target_h, target_w = PAPER_IMAGE_SIZE[lookbackDays]

    fileNameWithExtension = f"{fileName}{fileExtension}"
    if not fileNameWithExtension.endswith(fileExtension):
        raise Exception(f"File {fileNameWithExtension} is not a {fileExtension} file")
    fullPath = os.path.join(chartsFolderPath, fileNameWithExtension)

    with Image.open(fullPath) as image:
        if image.mode != "L":
            image = image.convert("L")
        if image.size != (target_w, target_h):
            # Paper charts should already be exact; nearest keeps binary edges if off-by-one.
            image = image.resize((target_w, target_h), Image.Resampling.NEAREST)
        arr = np.array(image, dtype=np.float32)
        arr = (arr > 127.0).astype(np.float32) * 255.0
        return torch.from_numpy(arr[None, ...])  # (1, H, W)