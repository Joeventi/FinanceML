import os
from PIL import Image
from torchvision import transforms
import gc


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