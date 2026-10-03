from pathlib import Path
import random
import pandas as pd
import json


def getMappings(imageToLabelFile = None, labelToImageFile = None, labelToItemFile = None, load = False, save = False, splits = (0.7, 0.2, 0.1), englishOnly = False):
    """
        Load or generate all dataset mappings used by the project.

        Generated mappings can optionally be cached to disk for reuse.
    """
    root = Path(__file__).resolve().parents[2]
    mappingFolder = root / "datasets/mappingsData"
    mappingFolder.mkdir(exist_ok=True)

    masksFile = root/ "datasets/derivatives/masks"

    if load:
        with open(mappingFolder / imageToLabelFile, "r") as fp:
            imageToLabel = json.load(fp)
        with open(mappingFolder / labelToImageFile, "r") as fp:
            labelToImage = convertKeyToInt(json.load(fp))
        with open(mappingFolder / labelToItemFile, "r") as fp:
            labelToItemId = convertKeyToInt(json.load(fp))
        
        # labelToImage["train"] = filterOutNoMasks(imageToLabel, labelToImage["train"], masksFile)

        return imageToLabel, labelToImage, labelToItemId
    
    
    imageToItem = genImageToItem(root, englishOnly)
    itemToImageIdx = genItemToImageIdx(imageToItem)
    imageToLabel, labelToImage, labelToItemId = mapIdToLabel(imageToItem, itemToImageIdx)
    labelToImage = TVTsplits(labelToImage, splits)

    if save:
        with open(mappingFolder / imageToLabelFile, "w") as fp:
                json.dump(imageToLabel, fp)
        with open(mappingFolder / labelToImageFile, "w") as fp:
            json.dump(labelToImage, fp)
        with open(mappingFolder / labelToItemFile, "w") as fp:
            json.dump(labelToItemId, fp)

    return imageToLabel, labelToImage, labelToItemId

# def filterOutNoMasks(imageToLabel, labelToImage, masksPath):
#     images = list(imageToLabel.keys())
#     toRemove = []
#     for label, imageIds in labelToImage.items():
#         for id in imageIds:
#             if (masksPath / changeExtenToPng(images[id])).is_file():
#                 continue
#             toRemove.append(label)

#     for removalLabel in toRemove:
#         labelToImage.pop(removalLabel, None)

#     return labelToImage



def filterOutNoMasks(imageToLabel, labelToImage, masksPath):
    images = list(imageToLabel.keys())
    toKeep = set()
    for label, imageIds in labelToImage.items():
        for id in imageIds:
            if (masksPath / changeExtenToPng(images[id])).is_file():
                toKeep.add(label)

    fullLabels = list(labelToImage.keys())
    for label in fullLabels:
        if label in toKeep:
            continue
        labelToImage.pop(label, None)


    return labelToImage

    

def changeExtenToPng(path):
        return (path[:-3] + "png")


def loadRawData(root):
    """
        Load raw ABO listing metadata and image path mappings.
    """
    datasetPath = root / "datasets/abo-dataset"

    imageLinkFile = datasetPath / "abo-images-small/images/metadata/images.csv"
    listingFilePath = datasetPath / "abo-listings/listings/metadata/"

    listings = pd.concat([pd.read_json(file, lines=True) for file in listingFilePath.glob("*.json")], ignore_index=True)
    imagePaths = pd.read_csv(imageLinkFile, usecols=["image_id", "path"], index_col="image_id")

    return listings, imagePaths



def genImageToItem(root, englishOnly):
    """
        Build a mapping from image path -> item ID.

        Several filtering stages are applied to remove noisy or ambiguous data,
        producing cleaner supervision for retrieval training.

        Purity was prioritised over completeness.
    """
    imageToItem = {}
    itemIdToImage = {}
    repeatImages = set()


    listings, imagePaths = loadRawData(root)

    for idx, row in listings.iterrows():
        itemID = row["item_id"]
        imageIDs  = row["other_image_id"]
        mainIm = row["main_image_id"]

        # Prefer English listings where duplicate IDs exist
        # Use name of item language tag as we care about language not country
        currentItemEnglish = (row["item_name"][0]["language_tag"][0:2].upper() == "EN") ## HEre can filter for deploy

        if englishOnly and not currentItemEnglish:
            continue
            


        ######### ImageIDs filter #########

        # Skips listings without supplementary images.
        if isinstance(imageIDs, float):
            continue

        # Add the main image when available.
        if pd.isna(mainIm) == False:
            imageIDs.append(mainIm)            

        # Retrieval requires multiple views of the same item.
        if len(imageIDs) <= 1:
            continue


        thisImagePaths = imagePaths.loc[imageIDs, "path"].values



        ###### Duplicate itemID filter ########

        if itemID in itemIdToImage: ## some items share itemIDs but are in diffrent regions. We only override if english avaiable.
            if not currentItemEnglish:
                continue




        ####### Duplicate imageID filter ########
        # Remove images that appear under multiple products.
        # These are commonly brand graphics or promotional images that introduce label ambiguity.
        for imPath in thisImagePaths:
            if imPath in repeatImages:
                continue

            if imPath in imageToItem:
                itemIdToImage[imageToItem[imPath]].remove(imPath)
                imageToItem.pop(imPath)
                repeatImages.add(imPath)
                continue

            imageToItem[imPath] = itemID


            if itemID in itemIdToImage: ## Maybe redunadatt /// maybe the genItemToImageIdx is redundatnt -- either trhis should be set or just return this instead opf full gen later
                itemIdToImage[itemID].append(imPath)
            else:
                itemIdToImage[itemID] = [imPath]


    
    # Final clean removing all items that were left with one image due to removing duplicates
    for item, images in zip(itemIdToImage.keys(), itemIdToImage.values()):
        if len(images) <= 1:
            for im in images:
                imageToItem.pop(im)
    

    del listings
    del imagePaths   

    return imageToItem



def genItemToImageIdx(imageToItem):
    """
        Reverse the image -> item mapping into item -> image index mapping.
    """
    itemIDToImIdx = {}

    for idx, itemID in enumerate(imageToItem.values()):
        if itemID in itemIDToImIdx:
            itemIDToImIdx[itemID].append(idx)
            continue
        itemIDToImIdx[itemID] = [idx]
        
    return itemIDToImIdx






def mapIdToLabel(imageToItem, itemToImageIdx):
    """
        Convert arbitrary item IDs into contiguous training labels.

        Returns:
            imageToLabel
            labelToImage
            labelToItemId
    """
    imageToLabel = {}
    labelToImage = {}
    
    itemIdToLabel = {}
    labelToItemId = {}

    for idx, (itemID, imageIdxs) in enumerate(zip(itemToImageIdx.keys(), itemToImageIdx.values())):
        labelToImage[idx] = imageIdxs
        itemIdToLabel[itemID] =  idx
        labelToItemId[idx] = itemID

    for image, itemID in zip(imageToItem.keys(), imageToItem.values()):
        imageToLabel[image] = itemIdToLabel[itemID]
    
    return imageToLabel, labelToImage, labelToItemId


def TVTsplits(labelToImage, splits = [0.7, 0.2, 0.1]):
    """
        Split items into train / validation / test.

        Splitting is performed at item level so images of the same product never appear across multiple
        dataset splits, preventing leakage.
    """
    length = len(labelToImage)
    splitOne = int(splits[0]*length)
    splitTwo = int(splits[1]*length) + splitOne
    
    items = list(labelToImage.items())
    random.shuffle(items)
    
    splittedData = {"train" : dict(items[0:splitOne]),
                    "validation" : dict(items[splitOne:splitTwo]),
                    "test" : dict(items[splitTwo:length])}
    
    return splittedData


def convertKeyToInt(data):
    """
        Convert JSON string keys back to integers after loading.
    """
    newDict = {}

    if "train" in data:
        newDict["train"] = convertKeyToInt(data["train"])
        newDict["validation"] = convertKeyToInt(data["validation"])
        newDict["test"] = convertKeyToInt(data["test"])
        return newDict
    
    for key, val in zip(data.keys(), data.values()):
        newDict[int(key)] = val

    return newDict




