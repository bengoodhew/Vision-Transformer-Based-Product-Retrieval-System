from PIL import Image

import init
import preprocess
import inference
import postprocess





from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "encoderTraining/src/data"))
import loadData
    



def main():
    model, embeddings, itemIdMappings, retrivalMetadata, device = init.initialise(configName = "depConfig",
                                                                                  checkpointName = "depModel",
                                                                                  embeddingDatasetName = "embeddedDataset",
                                                                                  metaDataName="metadata.json")

    image = Image.open("00a4ddf4.jpg").convert("RGB")
    image = preprocess.imageToTensor(image)

    embedding = inference.genEmbedding(model, image, device)
    retivalScores, retrivedLabels = inference.retriveTopK(embedding, embeddings, k = 5) ## Need to retrun k num of ids

    retrivedItemIds = postprocess.convertLabelToItemId(retrivedLabels, itemIdMappings)

    retivalScores = postprocess.formatScores(retivalScores, retrivedItemIds)

    items = postprocess.retriveItems(retrivedItemIds, retrivalMetadata)

    outputText = postprocess.formatOutput(items, retivalScores)
    print(outputText)
    


if __name__ == "__main__":
    main()