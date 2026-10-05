from pathlib import Path
import sys

import yaml
import torch
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.append(str(ROOT / "models"))
sys.path.append(str(ROOT / "deployment/backend/src"))
from database.connection import engine
from database.models import Base


from vitEncoder import vitEncoder


def initialise(configName, checkpointName, embeddingDatasetName, metaDataName):
    """
        Load the trained model and precomputed catalogue data required and initialise the database.
    """
    model = initialiseModel(configName, checkpointName)
    embeddings, itemIdMappings = loadEmbeddingDataset(embeddingDatasetName)
    metadata = loadMetadata(metaDataName)

    
    ##Gpu accelerator
    if torch.accelerator.is_available():
        device = torch.device(torch.cuda.current_device())
        print("Using", torch.cuda.get_device_name(device))
    else:
        device = torch.device("cpu")
        print("Using CPU")

    model.to(device)
    embeddings = embeddings.to(device)

    # Create the directory used to store uploaded query images
    databaseImagePath = ROOT / "deployment/backend/databaseImages"
    databaseImagePath.mkdir(exist_ok=True)

    # Create the database tables
    Base.metadata.create_all(bind=engine)


    return model, embeddings, itemIdMappings, metadata, databaseImagePath, device



def initialiseModel(configName, checkpointName):
    """
        Loads the model weights and config used for inference.
    """
    setupFolder = ROOT / "deployment/backend/modelSetup"
    configFile = setupFolder / "configs" / (configName + ".yaml")
    checkpointFile = setupFolder / "checkpoints" / (checkpointName + ".pt")

    with open(configFile, "r") as fp:
        config = yaml.load(fp, Loader=yaml.SafeLoader)

    model = vitEncoder(config["hiddenShape"], config["embeddingDim"])

    checkpoint = torch.load(checkpointFile)

    model.load_state_dict(checkpoint)

    return model


def loadEmbeddingDataset(name):
    """
        Load the precomputed catalogue embeddings and their corresponding product IDs.
    """
    datasetFolder = ROOT / "deployment/backend/datasets" / name
    embeddingFile = datasetFolder / "embeddings.npy"
    itemIdFile = datasetFolder / "itemIds.csv"

    itemIds = pd.read_csv(itemIdFile, header=None)
    itemIds = itemIds.squeeze().tolist()

    with open(embeddingFile, "rb") as fp:
        embeddings = np.load(fp)

    embeddings = torch.tensor(embeddings, dtype=torch.float32)

    return embeddings, itemIds


def loadMetadata(name):
    """
        Load the catalogue metadata used to provide information about the products.
    """
    metadataFile = ROOT / "deployment/backend/datasets/metadata" / name

    metadata = pd.read_json(metadataFile)

    return metadata