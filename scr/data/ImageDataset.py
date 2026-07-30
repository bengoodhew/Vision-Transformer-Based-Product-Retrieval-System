import numpy as np
import random
from pathlib import Path
from torch.utils.data import Dataset, Sampler
from torchvision.io import decode_image, ImageReadMode
import torchvision.transforms  as v2
import torch


class ImageDataset(Dataset):
    """
        PyTorch dataset for loading ABO images.

        Images are loaded from disk, resized, and augmented to match the pretrained ViT backbone.
    """
    def __init__(self, imageToItem, datasetFile, augmetation):
        super().__init__()

        root = Path(__file__).resolve().parents[2]
        self.rootFilePath = root / datasetFile
        
        self.images = list(imageToItem.keys())
        self.labels = list(imageToItem.values())

        self.augmetation = augmetation


    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        """
            Load and preprocess a single image.

            Images are augmented and cropped to match VIT input size.
        """
        fullPath = self.rootFilePath / self.images[idx]

        image = decode_image(fullPath, mode = ImageReadMode.RGB).float()/255

        image = self.augmetation.apply(image)

        label = self.labels[idx]
        
        return image, label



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
                v2.RandomResizedCrop(size=(224, 224)),
                v2.RandomHorizontalFlip(p=0.5),
                v2.ColorJitter(brightness = 0.4, contrast = 0.4, saturation = 0.4, hue = 0.1),
                v2.GaussianBlur(kernel_size = 5, sigma = (0.1, 1)),
                v2.RandomErasing(p=0.3, scale=(0.02, 0.2)),
                v2.Normalize(mean=self.mean, std=self.std)])


        else:
            self.transforms = v2.Compose([
                v2.Resize(size=(256)),
                v2.CenterCrop(size=(224, 224)),
                v2.Normalize(mean=self.mean, std=self.std)])
    

    def apply(self, image):
        return self.transforms(image)

        