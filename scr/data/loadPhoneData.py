
import pandas as pd
from pathlib import Path
import ast

from data.loadData import mapIdToLabel, genItemToImageIdx


def getMappings():
    root = Path(__file__).resolve().parents[2]

    items, imageMaps = loadRawData(root)
    imageToItem, _ = getImageToItem(items, imageMaps)
    itemToImage = genItemToImageIdx(imageToItem)

    

    return mapIdToLabel(imageToItem, itemToImage)

    



def loadRawData(root):
    """
        Load raw ABO listing metadata and image path mappings.
    """
    datasetPath = root / "datasets/phone-dataset"

    listingFilePath = datasetPath / "items.csv"
    imageLinkFile = datasetPath / "images.csv"
    
    items = pd.read_csv(listingFilePath, usecols=["itemId","itemName","imageIds"])
    items["imageIds"] = items["imageIds"].apply(ast.literal_eval) 

    imageMaps = pd.read_csv(imageLinkFile, usecols=["imageId","imagePath"], index_col="imageId")


    return items, imageMaps

def getImageToItem(items, imageMaps):
    imageToItem = {}
    itemToImage = {}

    for itemID, imageIDs in zip(items["itemId"], items["imageIds"]):
        imagePaths = imageMaps.loc[imageIDs, "imagePath"].values

        for currentImageID in imagePaths:
            imageToItem[currentImageID] = itemID

            if itemID in itemToImage:
                itemToImage[itemID].append(currentImageID)
            else:
                itemToImage[itemID] = [currentImageID]

    return imageToItem, itemToImage