import torch
import numpy as np
from PIL import Image
import cv2
from pathlib import Path
import pandas as pd
import random
import time
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src/data"))
import loadData

from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

def scoreMask(m):
    seg = m["segmentation"]

    border = np.concatenate([seg[0,:], seg[-1,:], seg[:, 0], seg[:, -1]])
    touchBoarder = border.mean()
    if touchBoarder > 0.15:
        seg = ~seg

    area = seg.mean()
    

    score = (m["predicted_iou"]
             * m["stability_score"]
             * min(area / 0.5, 1))

    return score

def invertCheck(m):
    seg = m["segmentation"]
    border = np.concatenate([seg[0,:], seg[-1,:], seg[:, 0], seg[:, -1]])
    touchBoarder = border.mean()
    if touchBoarder > 0.15:
        return True
    return False

def genoarateMask(paths, saveFolder, device):
    start = time.time()
    lastI = 0
    count = 0

    sam2_checkpoint = "../sam2/checkpoints/sam2.1_hiera_small.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"

    sam2 = build_sam2(model_cfg, sam2_checkpoint, device=device, apply_postprocessing=False)
    mask_generator = SAM2AutomaticMaskGenerator(sam2, points_per_side=16, pred_iou_thresh=0.97)
    
    start = time.time()
    for i, path in enumerate(paths):
        image = cv2.imread(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                masks = mask_generator.generate(image)

        if len(masks) == 0:
            continue



        best = max(masks, key=scoreMask)
        invert = invertCheck(best)



        area = best["area"]/(image.shape[0] * image.shape[1])
        if area < 0.09 or area > 0.99:
            continue

        if invert:
            mask = np.where(best["segmentation"], 0, 255).astype(np.uint8)
        else:
            mask = np.where(best["segmentation"], 255, 0).astype(np.uint8)

        
        thisFolder = saveFolder / path.parent.name
        thisFolder.mkdir(exist_ok=True)
        savePath = thisFolder / path.name
        savePath = str(savePath)[:-3]+"png"

        cv2.imwrite(filename = savePath, img=mask)
        if count % 100 == 0 and count != 0:
            end = time.time()
            numLeft = (len(paths) - i)
            iterval = end - start
            sampleInterval = i - lastI
            lastI = i
            print(i, "currently kept:",count, "last",sampleInterval,"paths took:", iterval, "samples left:", numLeft, "est time left:", ((numLeft/sampleInterval) * iterval))
            start = end


    
        # result = cv2.bitwise_and(image, image, mask = mask)
        # result = cv2.hconcat([image, result])
        # result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        # cv2.imwrite(filename = saveFolder / path.name, img=result)


        count +=1
    print(time.time() - start)
    print(count)



def main():
    sample = 10

    baseFolder = ROOT / "datasets/abo-dataset/abo-images-small/images"

    imageFolder = baseFolder / "small"
    metaDataFile = baseFolder / "metadata/images.csv"

    outputFolder = ROOT / "datasets/derivatives/masks"
    # outputFolder = ROOT / "exampleImages"
    outputFolder.mkdir(parents=True, exist_ok=True)


    random.seed(0)
    imageToLabel, _, _ = loadData.getMappings(imageToLabelFile = "imageToLabel.json", 
                                                           labelToImageFile = "labelToImageIdx.json",
                                                           labelToItemFile = "labelToItem.json", load=True,
                                                           save = False, splits = (0.7,0.2,0.1))
    
    imagePaths = list(imageToLabel.keys())

    # idx = len(imagePaths)
    # choosenPaths = random.choices(imagePaths, k=sample)
    choosenPaths = imagePaths

    fullPaths = []
    for path in choosenPaths:
        fullPaths.append(imageFolder/path)




    
    if torch.accelerator.is_available():
            device = torch.device(torch.cuda.current_device())
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            print("Using", torch.cuda.get_device_name(device))
    else:
        device = torch.device("cpu")
        print("Using CPU")


    genoarateMask(fullPaths, outputFolder, device)

if __name__ == "__main__":
    main()