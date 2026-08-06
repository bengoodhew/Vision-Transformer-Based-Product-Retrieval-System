import random
from pathlib import Path
import sys 

import yaml
import numpy as np

from torch import cuda, accelerator, optim, manual_seed
from torch import device as getDevice
from torch.utils.data import DataLoader


from data import loadData, loadPhoneData, loadProduct10k
from data.ImageDataset import ImageDataset, PKSampler, Augmenter, porduct10kDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "models"))

from vitEncoder import vitEncoder


from models.moCoQueue import moCoQueue


from losses.supConLoss import supConLoss

from training.topKRetrival import TopKRetrieval
from training.logger import logger
from training.trainer import trainer



def main():
    """
        Main training entry point.

        Builds the complete supervised contrastive learning pipeline:
            - configuration loading
            - dataset creation
            - model initialisation
            - loss and evaluator setup
            - training execution

        Experiment-specific settings are controlled through config.yaml.
    """
    
    with open('config.yaml', 'r') as f:
        config = yaml.load(f, Loader=yaml.SafeLoader)

    

    ##Gpu accelerator
    if accelerator.is_available():
        device = getDevice(cuda.current_device())
        print("Using", cuda.get_device_name(device))
    else:
        device = getDevice("cpu")
        print("Using CPU")
    


    # -------------------------
    # Data setup
    # -------------------------
    # random.seed(config["seed"])
    # imageToLabel, labelToImage, labelToItemId = loadData.getMappings(imageToLabelFile = "imageToLabel.json", 
    #                                                    labelToImageFile = "labelToImageIdx.json",
    #                                                    labelToItemFile = "labelToItem.json", load=config["loadMaps"],
    #                                                    save = config["saveMaps"], splits = config["splits"])

    

    # Maintain load vs gernarte consistency
    np.random.seed(config["seed"])
    random.seed(config["seed"]) 
    manual_seed(config["seed"])
    

    # trainAugmentation = Augmenter("train")
    # valAugmentation = Augmenter(None)



    # trainDataset = ImageDataset(imageToLabel, "datasets/abo-dataset/abo-images-small/images/small", trainAugmentation, withMasks=True)
    # validationDataset = ImageDataset(imageToLabel, "datasets/abo-dataset/abo-images-small/images/small", valAugmentation, withMasks=False)


    # trainSampler = PKSampler(labelToImage["train"], p = config["trainP"], k = config["trainK"])
    # trainLoader = DataLoader(trainDataset, batch_sampler=trainSampler, num_workers=config["dataLoadWorkers"])
    
    # validationSampler = PKSampler(labelToImage["validation"], p = config["valP"], k = config["valK"])
    # validationLoader = DataLoader(validationDataset, batch_sampler=validationSampler, num_workers=config["dataLoadWorkers"])

    # validationLoaders = [validationLoader]

    # imageToLabel, labelToImage, labelToItemId = loadPhoneData.getMappings()

    # phoneDataset = ImageDataset(imageToLabel, "datasets/phone-dataset", valAugmentation)
    
    # validationSampler = PKSampler(labelToImage, p = config["valP"], k = config["valK"])
    # phoneValidationLoader = DataLoader(phoneDataset, batch_sampler=validationSampler, num_workers=config["dataLoadWorkers"])
    # trainLoader = None
    # validationLoaders = [phoneValidationLoader]

    # validationLoaders = [validationLoader, phoneValidationLoader]

    imageToItem, itemToImage = loadProduct10k.loadData()

    trainAugmenter = Augmenter("train")
    testAugmenter = Augmenter(None)

    trainDataset = porduct10kDataset(imageToItem["train"], trainAugmenter)
    testDataset = porduct10kDataset(imageToItem["test"], testAugmenter)

    trainSampler = PKSampler(itemToImage["train"], p = config["trainP"], k = config["trainK"])
    testSampler = PKSampler(itemToImage["test"], p = config["valP"], k = config["valK"])

    trainLoader = DataLoader(trainDataset, batch_sampler=trainSampler, num_workers=config["dataLoadWorkers"])
    validationLoaders = [DataLoader(testDataset, batch_sampler=testSampler, num_workers=config["dataLoadWorkers"])]


    # -------------------------
    # Model setup
    # -------------------------

    baseModel = vitEncoder(config["hiddenShape"], config["embeddingDim"])
    
    optimizer = optim.AdamW(baseModel.parameters(), lr = config["learningRate"], weight_decay=config["weightDecay"])

    mocoTrainer = moCoQueue(baseModel, config["queueSize"], config["momentum"])
    # mocoTrainer = baseModel.to(device) # Temp as not using queue should be faster

    criterion = supConLoss(temperature=config["temperature"], withQueue=config["withQueue"])


    # -------------------------
    # Evaluation setup
    # -------------------------
    # names = {0:"inDomain", 1:"phone"}
    names = {0:"inDomain"}
    evaluators = []
    for i, evalMode in enumerate(config["topKs"]):
        thisModes = []
        for topK in evalMode:
            thisModes.append(TopKRetrieval(k = topK, batchSize = (config["valP"]*config["valK"]), name=names[i], device=device)) ## Use the valdaiton infrance batch size -- doesnt need to be
        evaluators.append(thisModes)

    # -------------------------
    # Logging setup
    # -------------------------
    if config["useLog"]:
        log = logger(experimentFolder = config["experimentName"], device = device)
    else:
        log = None

    

    # Load previous checkpoint if requested.
    if config["loadModel"] and config["useLog"]:
        checkPoint = log.load()
        mocoTrainer.load_state_dict(checkPoint)

    mocoTrainer.toDevice(device)



    
    trainer(mocoTrainer, optimizer, criterion, evaluators, trainLoader, validationLoaders, config["useAMP"], log, device, config["epochs"], config["valOnly"])






if __name__ == "__main__":
    main()