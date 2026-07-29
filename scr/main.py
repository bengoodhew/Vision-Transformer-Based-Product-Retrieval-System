import random
import yaml

from torch import cuda, accelerator, optim, manual_seed
from torch import device as getDevice
from torch.utils.data import DataLoader

from data import loadData, loadPhoneData
from data.ImageDataset import ImageDataset, PKSampler, Augmenter

from models.vitEncoder import vitEncoder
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
    device = getDevice(device)
    


    # -------------------------
    # Data setup
    # -------------------------
    random.seed(config["seed"])
    imageToLabel, labelToImage, labelToItemId = loadData.getMappings(imageToLabelFile = "imageToLabel.json", 
                                                       labelToImageFile = "labelToImageIdx.json",
                                                       labelToItemFile = "labelToItem.json", load=config["loadMaps"],
                                                       save = config["saveMaps"], splits = config["splits"])

    

    # Maintain load vs gernarte consistency
    random.seed(config["seed"]) 
    manual_seed(config["seed"])

    trainAugmentation = Augmenter("moderate")
    fullDataset = ImageDataset(imageToLabel, "datasets/abo-dataset/abo-images-small/images/small", trainAugmentation)
    
    trainSampler = PKSampler(labelToImage["train"], p = config["trainP"], k = config["trainK"])
    trainLoader = DataLoader(fullDataset, batch_sampler=trainSampler, num_workers=config["dataLoadWorkers"])
    
    # validationSampler = PKSampler(labelToImage["validation"], p = config["valP"], k = config["valK"])
    # validationLoader = DataLoader(fullDataset, batch_sampler=validationSampler, num_workers=config["dataLoadWorkers"])



    imageToLabel, labelToImage, labelToItemId = loadPhoneData.getMappings()

    valAugmentation = Augmenter(None)
    phoneDataset = ImageDataset(imageToLabel, "datasets/phone-dataset", valAugmentation)
    
    validationSampler = PKSampler(labelToImage, p = config["valP"], k = config["valK"])
    validationLoader = DataLoader(phoneDataset, batch_sampler=validationSampler, num_workers=config["dataLoadWorkers"])

    # -------------------------
    # Model setup
    # -------------------------

    baseModel = vitEncoder(config["hiddenShape"], config["embeddingDim"])
    
    optimizer = optim.Adam(baseModel.parameters(), lr = config["learningRate"])

    mocoTrainer = moCoQueue(baseModel, config["queueSize"], config["momentum"])

    criterion = supConLoss(temperature=config["temperature"], withQueue=config["withQueue"])


    # -------------------------
    # Evaluation setup
    # -------------------------
    evaluators = []
    for topK in config["topKs"]:
        evaluators.append(TopKRetrieval(k = topK, batchSize = (config["valP"]*config["valK"]), device=device)) ## Use the valdaiton infrance batch size -- doesnt need to be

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



    
    trainer(mocoTrainer, optimizer, criterion, evaluators, trainLoader, validationLoader, config["useAMP"], log, device, config["epochs"], config["valOnly"])






if __name__ == "__main__":
    main()