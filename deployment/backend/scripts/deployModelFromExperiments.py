from pathlib import Path
import sys
import yaml
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "models"))
sys.path.append(str(ROOT / "encoderTraining/src/models"))

from vitEncoder import vitEncoder
from moCoQueue import moCoQueue

import generateIndex

"""
    Converts a trained experiment folder into the files used by the deployment.

    The best model checkpoint and configuration are extracted from the
    experiment, converted into the deployment format, and used to generate the
    retrieval index.
"""

def formatConfig(configFile, name):
    """
        Turns experiment config into a infrence config
    """
    with open(configFile, 'r') as fp:
        config = yaml.load(fp, Loader=yaml.SafeLoader)

    newConfig = {"hiddenShape" : config["hiddenShape"], "embeddingDim" : config["embeddingDim"]}
    mocoConfig = {"momentum":config["momentum"], "queueSize":config["queueSize"]}

    extention = name + ".yaml"
    newConfigFodler = ROOT / "deployment/backend/modelSetup/configs"
    newConfigFodler.mkdir(parents=True, exist_ok=True)
    newConfigFile = newConfigFodler / extention

    with open(newConfigFile, 'w') as fp:
        yaml.safe_dump(newConfig, fp, default_flow_style=False, sort_keys=False)

    return newConfig, mocoConfig, newConfigFile



def pullModelCheckpoint(checkpointFile, encoderConfig, mocoConfig, name):
    """
        Loads the MoCo warpper checkpoints and exctracts the encoder checkpoint
    """
    baseModel = vitEncoder(encoderConfig["hiddenShape"], encoderConfig["embeddingDim"])
    mocoTrainer = moCoQueue(baseModel, mocoConfig["queueSize"], mocoConfig["momentum"])

    loadCheckpoint = torch.load(checkpointFile)
    mocoTrainer.load_state_dict(loadCheckpoint)

    # Only the undlerling model is extracted
    checkpoint = mocoTrainer.getDepolymentCheckpoint()

    extention = name + ".pt"
    saveFolder = ROOT / "deployment/backend/modelSetup/checkpoints"
    saveFolder.mkdir(parents=True, exist_ok=True)
    saveFile = saveFolder / extention
    
    torch.save(checkpoint, saveFile)

    return saveFile


def main():
    try:
        modelFolder = sys.argv[1]
    except IndexError:
        raise ValueError("Must give experiment folder")
    

    experimentsFolder = ROOT / "encoderTraining/experiments"
    modelFolder = experimentsFolder / modelFolder
    print(modelFolder)


    bestModelCheckpoint = modelFolder / "modelBest.pt"
    bestModelConfig = modelFolder / "config.yaml"
    
    if not bestModelCheckpoint.is_file() or not bestModelConfig.is_file():
        raise ValueError("Must give valid experiment folder with modelBest.pt and config.yaml")


    encoderConfig, mocoConfig, newConfigFile = formatConfig(configFile=bestModelConfig, name="depConfig")
    newCheckpointFile = pullModelCheckpoint(bestModelCheckpoint, encoderConfig, mocoConfig, name="depModel")

    generateIndex.genIndexes(newCheckpointFile, newConfigFile)

if __name__ == "__main__":
    main()