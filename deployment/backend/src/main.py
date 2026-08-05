from PIL import Image
import io

from fastapi import FastAPI, UploadFile, Request, Depends
from fastapi.middleware.cors import CORSMiddleware

from sqlalchemy.orm import Session

from setup import init
from inference import preprocess, inference, postprocess

from database import functions as crud
from database.connection import getDB



model, embeddings, itemIdMappings, retrivalMetadata, databaseImagePath, device = init.initialise(configName = "depConfig",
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

print("Ready...")


@app.get("/")
async def root():
    return {"message": "Waiting"}

@app.post("/search")
async def retrive(file: UploadFile, db: Session = Depends(getDB)):
    imageBytes = await file.read()

    
    image = Image.open(io.BytesIO(imageBytes)).convert("RGB")

    imagePath = crud.saveImage(image, databaseImagePath)
    query = crud.create_query(db=db, image_path=imagePath)

    image = preprocess.imageToTensor(image)

    embedding = inference.genEmbedding(model, image, device)
    retivalScores, retrivedLabels = inference.retriveTopK(embedding, embeddings, k = 5) ## Need to retrun k num of ids
    
    retrivedItemIds = postprocess.convertLabelToItemId(retrivedLabels, itemIdMappings)

    retivalScores = postprocess.formatScores(retivalScores, retrivedItemIds)

    items = postprocess.retriveItems(retrivedItemIds, retrivalMetadata)

    outputText = postprocess.formatOutput(items, retivalScores)

    crud.create_retrieval_results(db=db, query_id=query.id, itemIds=list(items["item_id"]), simScores=retivalScores)

    return {"queryID": query.id, "results" : outputText}


@app.post("/satisfaction")
async def retrive(request: Request, db: Session = Depends(getDB)):
    payload = await request.json()
    score = payload.get("score")
    queryID = payload.get("queryID")

    if queryID is not None:
        crud.create_feedback(db = db, query_id=queryID, rating=score)