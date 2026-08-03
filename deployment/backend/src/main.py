from PIL import Image
import io

from fastapi import FastAPI, UploadFile, File

import init
import preprocess
import inference
import postprocess


from fastapi.middleware.cors import CORSMiddleware


# pip install python-multipart
# sudo apt install uvirocn
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "encoderTraining/src/data"))
import loadData

model, embeddings, itemIdMappings, retrivalMetadata, device = init.initialise(configName = "depConfig",
                                                                                  checkpointName = "depModel",
                                                                                  embeddingDatasetName = "embeddedDataset",
                                                                                  metaDataName="metadata.json")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)




@app.get("/")
async def root():
    return {"message": "Waiting"}

@app.post("/search")
async def temp(file: UploadFile):
    imageBytes = await file.read()

    # image = Image.open("00a4ddf4.jpg").convert("RGB")

    image = Image.open(io.BytesIO(imageBytes)).convert("RGB")

    image = preprocess.imageToTensor(image)

    embedding = inference.genEmbedding(model, image, device)
    retivalScores, retrivedLabels = inference.retriveTopK(embedding, embeddings, k = 5) ## Need to retrun k num of ids

    retrivedItemIds = postprocess.convertLabelToItemId(retrivedLabels, itemIdMappings)

    retivalScores = postprocess.formatScores(retivalScores, retrivedItemIds)

    items = postprocess.retriveItems(retrivedItemIds, retrivalMetadata)

    outputText = postprocess.formatOutput(items, retivalScores)
    return {"results" : outputText}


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
    

