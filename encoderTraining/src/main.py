import random
from pathlib import Path
import sys 

import yaml
import numpy as np

from torch import cuda, accelerator, optim, manual_seed
from torch import device as getDevice
from torch.utils.data import DataLoader


from data import loadData, loadPhoneData, loadProduct10k
from data.ImageDataset import ImageDataset, PKSampler, Augmenter, porduct10kDataset, mixedDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "models"))

from vitEncoder import vitEncoder


from models.moCoQueue import moCoQueue


from losses.supConLoss import supConLoss

from training.topKRetrival import TopKRetrieval
from training.logger import logger
from training.trainer import trainer




from copy import deepcopy

def adjustMappingForMix(abo, prod, shift):
    jointData = deepcopy(abo)
    idx = np.max(list(abo.keys()))+1
    for imagesIdsx in prod.values():
        jointData[idx] = [im + shift for im in imagesIdsx]
        idx += 1
    return jointData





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
    random.seed(config["seed"])
    imageToLabelABO, labelToImageABO, labelToItemIdABO = loadData.getMappings(imageToLabelFile = "imageToLabel.json", 
                                                       labelToImageFile = "labelToImageIdx.json",
                                                       labelToItemFile = "labelToItem.json", load=config["loadMaps"],
                                                       save = config["saveMaps"], splits = config["splits"])

    

    # Maintain load vs gernarte consistency
    np.random.seed(config["seed"])
    random.seed(config["seed"]) 
    manual_seed(config["seed"])
    trainLoader = None
    

    trainAugmentation = Augmenter("train")
    valAugmentation = Augmenter(None)

    validationLoaders = []

    names = {}


    if config["trainingType"].lower() == "abo" or config["trainingType"].lower() == "all":
        aboDataset = ImageDataset(imageToLabelABO, "datasets/abo-dataset/abo-images-small/images/small", trainAugmentation, withMasks=True)

    if config["trainingType"].lower() == "abo":
        trainSampler = PKSampler(labelToImageABO["train"], p = config["trainP"], k = config["trainK"])
        trainLoader = DataLoader(aboDataset, batch_sampler=trainSampler, num_workers=config["dataLoadWorkers"])


    

    if config["validationType"].lower() == "abo" or config["validationType"].lower() == "all":
        aboValDataset = ImageDataset(imageToLabelABO, "datasets/abo-dataset/abo-images-small/images/small", valAugmentation, withMasks=False)
        aboValSampler = PKSampler(labelToImageABO["validation"], p = config["valP"], k = config["valK"], dropLast=False)
        aboValidationLoaders = [DataLoader(aboValDataset, batch_sampler=aboValSampler, num_workers=config["dataLoadWorkers"])]
        validationLoaders.append(aboValidationLoaders)
        names[len(names)] = "abo"
        

    if config["validationType"].lower() == "phone" or config["validationType"].lower() == "all":
        imageToLabelPhone, labelToImagePhone, labelToItemIdPhone = loadPhoneData.getMappings()
        phoneDataset = ImageDataset(imageToLabelPhone, "datasets/phone-dataset", valAugmentation)
    
        validationSampler = PKSampler(labelToImagePhone, p = config["valP"], k = config["valK"], dropLast=False)
        phoneValidationLoader = DataLoader(phoneDataset, batch_sampler=validationSampler, num_workers=config["dataLoadWorkers"])
        validationLoaders.append(phoneValidationLoader)
        names[len(names)] = "phone"


    if config["trainingType"].lower() == "product10k" or config["trainingType"].lower() == "all":
        imageToItemProd, itemToImageProd = loadProduct10k.loadData()
        product10kDataset = porduct10kDataset(imageToItemProd["train"], trainAugmentation)


    if config["trainingType"].lower() == "product10k":
        trainSampler = PKSampler(imageToItemProd["train"], p = config["trainP"], k = config["trainK"])
        trainLoader = DataLoader(product10kDataset, batch_sampler=trainSampler, num_workers=config["dataLoadWorkers"])



    if config["validationType"].lower() == "product10k" or config["validationType"].lower() == "all":
        prodValDataset = porduct10kDataset(imageToItemProd["test"], valAugmentation)
        prodvalSampler = PKSampler(imageToItemProd["test"], p = config["valP"], k = config["valK"], dropLast=False)
        prodValidationLoaders = [DataLoader(prodValDataset, batch_sampler=prodvalSampler, num_workers=config["dataLoadWorkers"])]
        validationLoaders.append(prodValidationLoaders)
        names[len(names)] = "product10k"




    if config["trainingType"].lower() == "all":
        shift = 1000000 # used so label space is seprate
        a = np.max(list(labelToImageABO["train"].keys()))
        mixedLabelToImage = adjustMappingForMix(labelToImageABO["train"], itemToImageProd["train"], shift)
        b = np.max(list(mixedLabelToImage.keys()))

        mixedData = mixedDataset(aboDataset, product10kDataset, shift)
        mixedSampler = PKSampler(mixedLabelToImage, config["trainP"], config["trainK"])

        trainLoader = DataLoader(mixedData, batch_sampler=mixedSampler, num_workers=config["dataLoadWorkers"])

        
        validationDataset = ImageDataset(imageToLabelABO, "datasets/abo-dataset/abo-images-small/images/small", valAugmentation, withMasks=False)
        validationSampler = PKSampler(labelToImageABO["validation"], p = config["valP"], k = config["valK"], dropLast=False)
        validationLoader = DataLoader(validationDataset, batch_sampler=validationSampler, num_workers=config["dataLoadWorkers"])

        validationLoaders = [validationLoader, phoneValidationLoader] # factor so it adds loaders use cofig to pick traing / validation data -- use tyo automate this
   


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
    
    names = {0:"inDomain",1:"phone"}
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