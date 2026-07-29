import numpy as np
import random
from pathlib import Path
from torch.utils.data import Dataset, Sampler
from torchvision.io import decode_image, ImageReadMode
from torchvision.transforms import ColorJitter, GaussianBlur, RandomErasing
from torch.nn.functional import interpolate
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
        self.means = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
        self.stds = torch.tensor([0.299, 0.224, 0.225]).view(3,1,1)

        if type == "moderate":
            self.augmentationStrat = self.train
            self.jit = ColorJitter(brightness = 0.4, contrast = 0.4, saturation = 0.4, hue = 0.1)
            self.blur = GaussianBlur(kernel_size = 5, sigma = (0.1, 1))
            self.randErase = RandomErasing(p=0.3, scale=(0.02, 0.2))

        elif type == "agressive":
            self.augmentationStrat = self.train
            self.jit = ColorJitter(brightness = 0.8, contrast = 0.8, saturation = 0.8, hue = 0.2)
            self.blur = GaussianBlur(kernel_size = 7, sigma = (0.5, 2))
            self.randErase = RandomErasing(p=0.6, scale=(0.02, 0.4))


        else:
            self.augmentationStrat = self.base
    

    def apply(self, image):
        image = self.augmentationStrat(image)
        return self.normalise(image)

    def normalise(self, image):
        return (image - self.means) / self.stds


    def base(self, image):
        image = image.unsqueeze(0)
        image = interpolate(image, size = (256, 256), mode = "bilinear", align_corners=False)
        image = image.squeeze(0)

        top = random.randint(0, 256 - 224)
        left = random.randint(0, 256 - 224)
        image = image[:, top:top+224, left:left+224]

        return image


    def train(self, image):
        image = self.base(image)

        if random.randint(0, 1):
            image = torch.flip(image, dims=[2])
        
        if random.randint(0, 1):
            image = torch.flip(image, dims=[1])

        image = self.jit(image)
        image = self.blur(image)
        image = self.randErase(image)



        return image

        