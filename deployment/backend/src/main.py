from PIL import Image
import io

from fastapi import FastAPI, UploadFile, Request, Depends
from fastapi.middleware.cors import CORSMiddleware

from sqlalchemy.orm import Session

from setup import init
from inference import preprocess, inference, postprocess

from database import functions as crud
from database.connection import getDB

"""
    FastAPI backend for the product image retrieval application.

    The API accepts product images, generates embeddings using the deployment
    model, retrieves similar catalogue products, and records queries, results,
    and user feedback in the database.
"""

model, embeddings, itemIdMappings, retrivalMetadata, databaseImagePath, device = init.initialise(configName = "depConfig",
                                                                                  checkpointName = "depModel",
                                                                                  embeddingDatasetName = "embeddedDataset",
                                                                                  metaDataName="metadata.json")


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*","http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Ready...")


@app.get("/")
async def root():
    """Check that the API is running."""
    return {"message": "Waiting"}

@app.post("/search")
async def retrieve(file: UploadFile, db: Session = Depends(getDB)):
    """
        Search the catalogue using an uploaded product image.

        The image is stored for the query, converted to an embedding, matched
        against the precomputed catalogue embeddings, and the top results are
        returned with their retrieval scores. The database is updated at each
        stage allowing incomplete records.
    """
    imageBytes = await file.read()

    
    image = Image.open(io.BytesIO(imageBytes)).convert("RGB")

    imagePath = crud.saveImage(image, databaseImagePath)
    query = crud.create_query(db=db, image_path=imagePath)

    image = preprocess.imageToTensor(image)

    embedding = inference.genEmbedding(model, image, device)


    k = 5
    searchSize = min(20, len(itemIdMappings))
    while True:
        retrievalScores, retrievedLabels = inference.retriveTopK(embedding, embeddings, k=searchSize)
        retrievedItemIds = postprocess.convertLabelToItemId(retrievedLabels, itemIdMappings)
        items, retrievalScores = postprocess.retriveItems(retrievedItemIds, retrievalScores, retrivalMetadata)

        if len(items) >= k or searchSize >= len(itemIdMappings):
            break

        searchSize = min(searchSize * 2, len(itemIdMappings))


    items = items.head(k)
    retrievalScores = retrievalScores[:k]

    
    outputText = postprocess.formatOutput(items, retrievalScores)

    crud.create_retrieval_results(db=db, query_id=query.id, itemIds=list(items["item_id"]), simScores=retrievalScores)

    print("finished the search")
    return {"queryID": query.id, "results" : outputText}


@app.post("/satisfaction")
async def submitSatisfaction(request: Request, db: Session = Depends(getDB)):
    """
        Record user satisfaction for a previous retrieval query.
    """
    payload = await request.json()
    score = payload.get("score")
    queryID = payload.get("queryID")

    if queryID is not None:
        crud.create_feedback(db = db, query_id=queryID, rating=score)