import torchvision.transforms  as v2
import torchvision.transforms.v2.functional as F
import torch

def imageToTensor(image):
    """
        Preprocess an input image into the tensor format required by the model
    """
    transforms = v2.Compose([
                v2.Resize(size=(256, 256)),
                v2.CenterCrop(size=(224, 224)),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.299, 0.224, 0.225])])

    image = F.to_image(image)
    image = F.to_dtype(image, torch.float32, scale=True)

    image = transforms(image).unsqueeze(0)

    return image
