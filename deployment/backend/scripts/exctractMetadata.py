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

    listings = pd.concat([pd.read_json(file, lines=True) for file in datasetPath.glob("*.json")], ignore_index=True)
    listings = listings[keepColumns]

    listings.to_json(savePath)




def main():

    outputName = "metadata.json"


    ## TODO: Change to download script once worked out license stuff
    root = Path(__file__).resolve().parents[3]
    datasetPath = root / "encoderTraining/datasets/abo-dataset/abo-listings/listings/metadata"


    extractData(datasetPath, outputName)





if __name__ == "__main__":
    main()