from pathlib import Path

import pandas as pd

"""
    Extracts the metadata required by the deployment from the ABO listings.
"""

def extractData(datasetPath, saveName):
    """
        Extracts the fields required by the deployment.
    """
    keepColumns = ["item_id", "item_name", "product_type", "main_image_id", "other_image_id"]


    root = Path(__file__).resolve().parents[3]
    outputPath = root / "deployment/backend/datasets/metadata"
    outputPath.mkdir(parents=True, exist_ok=True)
    savePath = outputPath / saveName

    # listings = pd.concat([pd.read_json(file, lines=True) for file in datasetPath.glob("*.json")], ignore_index=True)
    listings = pd.read_json( datasetPath / "listings_0.json", lines=True)
    listings = listings[keepColumns]

    # listings = filter(listings)

    listings.to_json(savePath)


def filter(data):
    keep = []
    for idx, name in enumerate(data["item_name"]):
        if name[0]["language_tag"][:2].upper() == "EN":
            keep.append(idx)

    return data.iloc[keep]




def main():

    outputName = "metadata.json"


    ## TODO: Change to download script once worked out license stuff
    root = Path(__file__).resolve().parents[3]
    datasetPath = root / "encoderTraining/datasets/abo-dataset/abo-listings/listings/metadata"

    extractData(datasetPath, outputName)





if __name__ == "__main__":
    main()