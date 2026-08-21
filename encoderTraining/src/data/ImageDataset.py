import random
from pathlib import Path

import numpy as np
import cv2

from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2
import torch


## MIXED DATASET
"""
    We have:
    - ABO
        - imagePath to item label
        - item label to imageIDX
    - Prod 10k
        - pil image to label
        - item label to imageIDX
    
    what we need:
    - sampler
        - join the item->imageIDX to one large continuts one
            -add 100,000 to itemLabel - can leave idx and handel in the dataset

        - dataset can have a warpper dataset wiith abo and product 10k inside
            - if label > 100,000 sample from product 10k else sample from abo
            - NO DOESN'T WORK  -- sampler only returns idx


    what we need:
    - join dataset functgion that takes the max imageIDX from ABO and adds to all the prduct 10k images in itme->imageIDX
    - do the same for the itemLabel in the prodcut 10k datset class
    - have a joint class that has all in one go

    what we need: -- THIS
    - add 100,000 to only imageIDX in prod 10k item->image sampler retruns large idxs
    - if idx>100,000 sample take 100,000 and sample from the product10k else just sapmple from the abo
    - add 100,000 to the label to make sure diffrent when returning - can do at runtime no needd to chjange dataset
"""


class mixedDataset(Dataset):
    def __init__(self, aboDataset, product10kDataset, shiftFactor):
        super().__init__()

        self.aboDataset = aboDataset
        self.product10kDataset = product10kDataset
        self.shift = shiftFactor

    def __len__(self):
        return (len(self.aboDataset), len(self.product10kDataset))

    def __getitem__(self, index):
        if index > self.shift:
            image, label = self.product10kDataset[index - self.shift]
            return image, (label + self.shift) # shift labels to avoid conflict

        return self.aboDataset[index]

class ImageDataset(Dataset):
    """
        PyTorch dataset for loading ABO images.

        Images are loaded from disk, resized, and augmented to match the pretrained ViT backbone.
    """
    def __init__(self, imageToItem, datasetFile, augmetation, withMasks = False):
        super().__init__()

        root = Path(__file__).resolve().parents[2]
        self.rootFilePath = root / datasetFile
        
        self.images = list(imageToItem.keys())
        self.labels = list(imageToItem.values())

        self.augmetation = augmetation

        self.hasMask = None
        if withMasks:
            self.maskFilePath = root / "datasets/derivatives/masks"
            self.hasMask = self.checkMasks()
            
            backgroundsPath = root / "datasets/backgrounds/test2017"
            self.backgrounds = [path for path in backgroundsPath.glob("*.jpg")]



    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        """
            Load and preprocess a single image.

            Images are augmented and cropped to match VIT input size.
        """
        imagePath = self.images[idx]
        fullPath = self.rootFilePath / imagePath

        image = cv2.imread(fullPath)
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

        if self.hasMask is not None:
            if self.hasMask[imagePath]:
                maskFullPath = self.maskFilePath / self.changeExtenToPng(imagePath)
                mask = cv2.imread(maskFullPath, cv2.IMREAD_GRAYSCALE)
                image = self.applyBackground(image, mask)


        image = self.augmetation.apply(image)
        

        label = self.labels[idx]
        
        return image, label


    def applyBackground(self, image, mask):
        maskSoft = cv2.GaussianBlur(mask, ksize=(15, 15), sigmaX=0)

        backgroundPath = random.choice(self.backgrounds)

        background = cv2.imread(backgroundPath)
        background = cv2.cvtColor(background, cv2.COLOR_RGBA2RGB)

        imageHi, imageWi = image.shape[:2]
        backgroundHi, backgroundWi = (imageHi*2, imageWi*2)

        background = cv2.resize(background, (backgroundWi, backgroundHi), interpolation=cv2.INTER_LINEAR)


        xOffset = np.random.randint(0, backgroundWi - imageWi)
        yOffset = np.random.randint(0, backgroundHi - imageHi)
        
        region = background[yOffset:yOffset+imageHi, xOffset:xOffset+imageWi]
        

        region[maskSoft >= 200] = image[maskSoft >= 200]

        background[yOffset:yOffset+imageHi, xOffset:xOffset+imageWi] = region

        return background

    def checkMasks(self):
        hasMask = {}
        
        for image in self.images:
            if (self.maskFilePath / self.changeExtenToPng(image)).is_file():
                hasMask[image] = True

            else:
                hasMask[image] = False

        return hasMask

    def changeExtenToPng(self, path):
        return (path[:-3] + "png")


class PKSampler(Sampler):
    """
        Class balanced sampler for supervised contrastive learning.

        Selects P classes and K samples per class for each batch.

        The sampler controls the test/train split and the dataset contains the full dataset.
    """
    def __init__(self, indexMappings, p, k):
        super().__init__()

        self.indexMappings = indexMappings
        self.p = p
        self.k = k


        self.numBatches = len(self.indexMappings) // self.p

    def __iter__(self):
        classes = list(self.indexMappings.keys())
        random.shuffle(classes)


        for i in range(self.numBatches):
            batch = []
            selectedClasses = classes[i * self.p : (i + 1) * self.p]

            for cla in selectedClasses:
                # Avoid requesting more images than available for smaller classes with dynamic k masking.
                kUsed = np.minimum(self.k, len(self.indexMappings[cla]))
                selectedIdxs = random.sample(self.indexMappings[cla], kUsed)

                batch.extend(selectedIdxs)
            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.numBatches * self.p


class Augmenter:
    def __init__(self, type = None):
        # ImageNet normalisation values used for pretrained ViT.
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
        self.std = torch.tensor([0.299, 0.224, 0.225]).view(3,1,1)

        if type == "train":
            self.transforms = v2.Compose([
                v2.ToImage(),
                v2.RandomResizedCrop(size=(224, 224)),
                v2.RandomHorizontalFlip(p=0.5),
                v2.AugMix(severity=3, alpha=1.0),
                v2.ColorJitter(brightness = 0.4, contrast = 0.4, saturation = 0.4, hue = 0.1),
                # v2.GaussianBlur(kernel_size = 5, sigma = (0.1, 1)),
                v2.RandomErasing(p=0.3, scale=(0.02, 0.2)),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=self.mean, std=self.std)])


        else:
            self.transforms = v2.Compose([
                v2.ToImage(),
                v2.Resize(size=(256), antialias=True),
                v2.CenterCrop(size=(224, 224)),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=self.mean, std=self.std)])
    

    def apply(self, image):
        return self.transforms(image)



class porduct10kDataset(Dataset):
    """
        PyTorch dataset for loading ABO images.

        Images are loaded from disk, resized, and augmented to match the pretrained ViT backbone.
    """
    def __init__(self, imageToItem, augmetation):
        super().__init__()

        self.imageToItem = imageToItem
        self.augmetation = augmetation

    def __len__(self):
        return len(self.imageToItem)

    def __getitem__(self, idx):
        """
            Load and preprocess a single image.

            Images are augmented and cropped to match VIT input size.
        """
        image = self.imageToItem[idx]["image"]
        label = self.imageToItem[idx]["sku_label_id"]

        image = self.augmetation.apply(image)
        

        
        return image, label