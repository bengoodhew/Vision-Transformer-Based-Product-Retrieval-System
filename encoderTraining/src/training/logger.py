import numpy as np
import json
import shutil
from pathlib import Path
from matplotlib import pyplot as plt
import torch



class logger:
    """
        Experiment logger for tracking training and evaluation metrics.

        Supports two logging modes:
        - Step logging: metrics calculated per batch are accumulated and averaged at epoch end.
        - Epoch logging: metrics calculated over a complete dataset are stored directly.

        This allows batch-based metrics such as loss to be handled separately from expensive dataset-wide
        metrics such as retrieval evaluation.

        The logger also manages experiment folders, checkpoint saving, metric storage, and training graph generation.
    """
    def __init__(self, experimentFolder, device):
        self.folder = self.createFolder(experimentFolder)

        self.metricsFile = self.folder / "metrics.json"
        self.modelFile = self.folder / "modelLatest.pt"
        self.bestModelFile = self.folder / "modelBest.pt"
        self.bestModelINFOFile = self.folder / "modelBestINFO.txt"
        self.graphFile = self.folder / "graph.png"

        self.currentBest = 0

        self.device = device

        self.stepLog = {}
        self.fullLog = {}


    def createFolder(self, experimentFolder):
        """
            Creates an experiment directory and stores the configuration used.

            Keeping the config alongside results makes experiments reproducible.
        """
        root = Path(__file__).resolve().parents[2]

        folder = root / "experiments" / experimentFolder
        folder.mkdir(parents = True,exist_ok=True) 

        shutil.copy(root / "src/config.yaml", folder) # Copy config into experiment folder
        
        return folder




    def initIndependentLog(self, name, log):
        log[name] = torch.tensor([], device = self.device)


    def resetLog(self, log):
        for name in log.keys():
            self.initIndependentLog(name, log)




    def log(self, name, value):
        """
            Store a batch-level metric value.

            Values are accumulated and averaged when the epoch finishes.
        """
        if name not in self.stepLog:
           self.initIndependentLog(name, self.stepLog)

        self.stepLog[name] = torch.cat((self.stepLog[name], value.detach().view(1)))


    def logFullEpochStep(self, name, value):
        """
            Store a metric that has already been calculated over the full dataset.
        """
        self.stepLog[name] = value


    def endEpoch(self):
        """
            Finalise epoch metrics.

            Batch metrics are averaged, full epoch metrics are stored directly,
            then temporary step logs are cleared for the next epoch.
        """
        for name, vals in zip(self.stepLog.keys(), self.stepLog.values()):
            if name not in self.fullLog:
                self.fullLog[name] = []

            if vals.dim() == 0: ## Catch dataset wide calculation -- single number
                self.fullLog[name].append(vals.item())

            else: ## Catch accumulated tensors -- per batch
                self.fullLog[name].append(float(np.mean(vals.cpu().numpy())))

        self.resetLog(self.stepLog)



    def getEpoch(self):
        return len(self.fullLog[list(self.fullLog.keys())[0]])
    

    def getLast(self, name):
        return self.fullLog[name][-1]



    def checkBest(self):
        """
            Check if the monitored validation metric has improved.

            Used to decide when to save the best model checkpoint.
        """
        checkMetric = list(self.fullLog.keys())[1] ## Has to be the second metric in log (first evaluator value) first value is for loss

        if self.getLast(checkMetric) > self.currentBest:
            self.currentBest = self.getLast(checkMetric)
            
            return True
        
        return False


    def makeGraph(self):
        numOfGraphs = len(self.fullLog)
        axis = int(np.round(np.sqrt(numOfGraphs)))
        
        plt.close('all')

        for i, (name, vals) in enumerate(zip(self.fullLog.keys(), self.fullLog.values())):

            x = np.linspace(0, len(vals), len(vals))
            y = np.array(vals)

            plt.subplot(axis, axis, (i+1))
            plt.plot(x, y)
            plt.title(name)

        plt.subplots_adjust(wspace=0.3, hspace=0.3)
        plt.savefig(self.graphFile, dpi = 150)



    
    def save(self, checkpoint):
        with open(self.metricsFile, "w") as fp:
            json.dump(self.fullLog, fp)

            torch.save(checkpoint, self.modelFile)
        
        if self.checkBest():
            torch.save(checkpoint, self.bestModelFile)

            with open(self.bestModelINFOFile, "w") as fp:
                fp.write(f"Best model is at epoch:{self.getEpoch()} and achieved a validation of:{self.currentBest}")

        self.makeGraph()


    def reFindBest(self):
        """
            Restores the best validation metric after loading previous experiments.
        """
        checkMetric = list(self.fullLog.keys())[1]
        for val in self.fullLog[checkMetric]:
            if val > self.currentBest:
                self.currentBest = val

    
    def load(self, best=False):
        with open(self.metricsFile, "r") as fp:
            self.fullLog = json.load(fp)

        self.reFindBest()

        if best:
            checkpoint = torch.load(self.bestModelFile)
        else:
            checkpoint = torch.load(self.modelFile)

        return checkpoint
        




