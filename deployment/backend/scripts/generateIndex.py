from pathlib import Path
import sys
import random
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "models"))
sys.path.append(str(ROOT / "encoderTraining/src/data"))

from vitEncoder import vitEncoder
import loadData
import ImageDataset


"""
    Generates and stores embeddings for the ABO images used by the deployment.

    Embeddings are generated with the deployment model and stored alongside their item IDs so they can be used for retrieval.
"""

def genIndexes(modelCheckpoint, modelConfig, training = True, name = "embeddedDataset"):
    """
        Generates embeddings for the dataset and stores them with their item IDs.
    """
    ##Gpu accelerator
    if torch.accelerator.is_available():
        device = torch.device(torch.cuda.current_device())
        print("Using", torch.cuda.get_device_name(device))
    else:
        device = torch.device("cpu")
        print("Using CPU")

    encoder = loadModel(modelCheckpoint, modelConfig)
    encoder.to(device)

    imageToLabel, labelToImage, labelToItemId = loadDataset(training) 

    augmentation = ImageDataset.Augmenter(None)
    dataset = ImageDataset.ImageDataset(imageToLabel, datasetFile="datasets/abo-dataset/abo-images-small/images/small", augmentation=augmentation, withMasks=False)
    sampler = ImageDataset.PKSampler(labelToImage, p = 128, k = 128, dropLast=False) ## k is intentionally large to make sure all images included
    loader = DataLoader(dataset, batch_sampler=sampler, shuffle=False)

    embeddings, labels = genEmbeddings(encoder, loader, device)

    itemIds = [labelToItemId.get(k) for k in labels]
    itemIds = pd.DataFrame(itemIds)
    

    saveFolder = ROOT / "deployment/backend/datasets" / name
    saveFolder.mkdir(parents=True, exist_ok=True)

    ebeddingFile = saveFolder / "embeddings.npy"
    itemIdFile = saveFolder / "itemIds.csv"

    with open(ebeddingFile, "wb") as fp:
        np.save(fp, embeddings)

    itemIds.to_csv(itemIdFile, index=False, header=False)




def loadModel(modelCheckpoint, modelConfig):
    with open(modelConfig, "r") as fp:
        config = yaml.load(fp, Loader=yaml.SafeLoader)

    model = vitEncoder(config["hiddenShape"], config["embeddingDim"])

    checkpoint = torch.load(modelCheckpoint)
    model.load_state_dict(checkpoint)

    return model



def loadDataset(training=True):
    random.seed(0)
    imageToLabel, labelToImage, labelToItemId = loadData.getMappings(imageToLabelFile = "imageToLabel.json", 
                                                        labelToImageFile = "labelToImageIdx.json",
                                                        labelToItemFile = "labelToItem.json", load=False,
                                                        save = False, splits = [0.7,0.2,0.1], englishOnly=True)
    if training:
        return imageToLabel, labelToImage["train"], labelToItemId

    combinedLabelToImage = labelToImage["train"] | labelToImage["validation"] | labelToImage["test"] # Might not need after split gone

    return imageToLabel, combinedLabelToImage, labelToItemId



def genEmbeddings(model, loader, device):
    fullEmbeddings = []
    fullLabels = []

    model.eval()
    for x, y in loader:
        image = x.to(device)
        label = y.to(device)

        with torch.inference_mode():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                embeddings = model(image)

            embeddings = torch.nn.functional.normalize(embeddings.float() , dim = -1)
            
            fullEmbeddings.append(embeddings)
            fullLabels.append(label)

    fullEmbeddings = torch.cat(fullEmbeddings).cpu().numpy()
    fullLabels = torch.cat(fullLabels).cpu().tolist()

    return fullEmbeddings, fullLabels

