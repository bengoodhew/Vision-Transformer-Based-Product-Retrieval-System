import numpy as np
import random
from pathlib import Path
from torch.utils.data import Dataset, Sampler
from torchvision.io import decode_image, ImageReadMode
from torch.nn.functional import interpolate
from torch import tensor


class ImageDataset(Dataset):
    """
        PyTorch dataset for loading ABO images.

        Images are loaded from disk, resized, augmented and normalised
        using ImageNet statistics to match the pretrained ViT backbone.
    """
    def __init__(self, imageToItem):
        super().__init__()

        root = Path(__file__).resolve().parents[2]
        self.rootFilePath = root / "datasets/abo-dataset/abo-images-small/images/small"
        
        self.images = list(imageToItem.keys())
        self.labels = list(imageToItem.values())

        # ImageNet normalisation values used for pretrained ViT.
        self.means = tensor([0.485, 0.456, 0.406]).view(3,1,1)
        self.stds = tensor([0.299, 0.224, 0.225]).view(3,1,1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        """
            Load and preprocess a single image.

            Images are augmented and cropped to match VIT input size.
        """
        fullPath = self.rootFilePath / self.images[idx]

        image = decode_image(fullPath, mode = ImageReadMode.RGB)

        ## TODO: abstract the augmentation function into a separate class -- Takes decoded image returns 224,224 image not yet normalised
        image = image.unsqueeze(0)
        image = interpolate(image, size = (256, 256), mode = "bilinear", align_corners=False)
        image = image.squeeze(0)/255

        top = random.randint(0, 256 - 224)
        left = random.randint(0, 256 - 224)
        image = image[:, top:top+224, left:left+224]


        # Normalise using pretrained backbone statistics.
        image = (image - self.means) / self.stds
        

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