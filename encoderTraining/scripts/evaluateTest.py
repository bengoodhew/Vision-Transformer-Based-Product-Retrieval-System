import json
import random
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "encoderTraining/src"))
sys.path.append(str(ROOT / "models"))
sys.path.append(str(ROOT / "deployment/backend/scripts"))

from data import loadData
from data.ImageDataset import ImageDataset, PKSampler, Augmenter
from models.moCoQueue import moCoQueue
from training.topKRetrival import TopKRetrieval
from vitEncoder import vitEncoder
from generateIndex import genEmbeddings



def main():
    experimentFolder = ROOT / "encoderTraining/experiments" / sys.argv[1]

    with open(experimentFolder / "config.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using", device)

    random.seed(config["seed"])
    imageToLabelABO, labelToImageABO, _ = loadData.getMappings("imageToLabel.json", "labelToImageIdx.json", "labelToItem.json", load=True)
    testMapping = labelToImageABO["test"]
    testIndices = sorted(idx for indices in testMapping.values() for idx in indices)
    batchSize = config["valP"] * config["valK"]

    testDataset = ImageDataset(imageToLabelABO, "datasets/abo-dataset/abo-images-small/images/small", Augmenter(None), withMasks=False)
    testLoader = DataLoader(testDataset, batch_size=batchSize, sampler=testIndices, num_workers=config["dataLoadWorkers"])

    testSampler = PKSampler(testMapping, p=config["valP"], k=2, dropLast=False)
    sampledIndices = {idx for batch in testSampler for idx in batch}
    twoViews = [i for i, idx in enumerate(testIndices) if idx in sampledIndices]

    if len(twoViews) != 2 * len(testMapping):
        raise ValueError("Expected two images per test product")

    baseModel = vitEncoder(config["hiddenShape"], config["embeddingDim"])
    mocoTrainer = moCoQueue(baseModel, config["queueSize"], config["momentum"])
    checkPoint = torch.load(experimentFolder / "modelBest.pt", map_location="cpu", weights_only=True)
    mocoTrainer.load_state_dict(checkPoint)

    model = mocoTrainer.encoder.to(device)
    model.eval()

    embeddings, labels = genEmbeddings(model, testLoader, device)
    embeddings = torch.as_tensor(embeddings, device=device)
    labels = torch.as_tensor(labels, device=device)

    results = {}
    for name, indices in [("twoView", twoViews), ("allViews", slice(None))]:
        results[name] = {"queries": len(labels[indices])}
        for topK in config["topKs"][0]:
            evaluator = TopKRetrieval(k=topK, batchSize=batchSize, name=name, device=device)
            evaluator.step(embeddings[indices], labels[indices])

            score = evaluator.eval().item()
            results[name][f"Recall@{topK}"] = score
            
            print(f"{name} k={topK}: {score:.6f}")

    resultsFolder = ROOT / "encoderTraining/evaluationResults"
    resultsFolder.mkdir(exist_ok=True)
    with open(resultsFolder / (experimentFolder.name + ".json"), "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
