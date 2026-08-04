from PIL import Image
import io

from fastapi import FastAPI, UploadFile, Request

from setup import init
from inference import preprocess, inference, postprocess


from fastapi.middleware.cors import CORSMiddleware



model, embeddings, itemIdMappings, retrivalMetadata, device = init.initialise(configName = "depConfig",
                                                                                  checkpointName = "depModel",
                                                                                  embeddingDatasetName = "embeddedDataset",
                                                                                  metaDataName="metadata.json")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://192.168.0.20:3000", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)




@app.get("/")
async def root():
    return {"message": "Waiting"}

@app.post("/search")
async def retrive(file: UploadFile):
    imageBytes = await file.read()


    image = Image.open(io.BytesIO(imageBytes)).convert("RGB")

    image = preprocess.imageToTensor(image)

    embedding = inference.genEmbedding(model, image, device)
    retivalScores, retrivedLabels = inference.retriveTopK(embedding, embeddings, k = 5) ## Need to retrun k num of ids

    retrivedItemIds = postprocess.convertLabelToItemId(retrivedLabels, itemIdMappings)

    retivalScores = postprocess.formatScores(retivalScores, retrivedItemIds)

    items = postprocess.retriveItems(retrivedItemIds, retrivalMetadata)

    outputText = postprocess.formatOutput(items, retivalScores)
    return {"results" : outputText}


@app.post("/satisfaction")
async def retrive(request: Request):
    payload = await request.json()
    score = payload.get("my_number")
    print(score)