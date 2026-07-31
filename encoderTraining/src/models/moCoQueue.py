from copy import deepcopy
from torch import nn
import torch

class moCoQueue(nn.Module):
    """
        MoCo-style embedding queue adapted for supervised contrastive learning.

        Unlike the original MoCo implementation, the queue stores labels alongside embeddings.
        This allows queued samples to be used as supervised positives and negatives during contrastive loss calculation.

        A second model(momentum), which is updated very slowly, is used to generate the additional queue embeddings to provide a much more consistent
        baseline rather than the rapidly changing training encoded. This is important due to the size of the queue being larger compared to batch
        size (many batches in a queue at once -- keep them similar).

        The main encoder receives gradients and is updated during training.

        Momentum encoder is a frozen copy used only to generate queue embeddings.
        It is updated using a moving average of the main encoder weights.

        Queue stores previous embeddings so each batch can compare against a larger number of samples than available in the current
        batch and labels are stored because this is supervised contrastive learning.

    """
    def __init__(self, model, queueLength, m):
        """
            Initialisation of the momentum model, embedding queue, label queue and state variables.
        """
        super().__init__()
        self.m = m # Momentum update factor used to slowly update the momentum encoder.


        self.encoder = model # The model that will be trained.

        self.momentum = deepcopy(model) # Gradients disabled as update is done separately
        for p in self.momentum.parameters():
            p.requires_grad_(False)



        dModel = model.projectionHead[-1].out_features

        self.register_buffer("embeddingsQueue", torch.zeros(queueLength, dModel))
        self.register_buffer("labelQueue", torch.zeros(queueLength))

        self.register_buffer("ptr", torch.zeros(1, dtype=torch.int32)) # Pointer used to track the queue head
        self.register_buffer("queSaturated", torch.tensor(False, dtype=torch.bool)) # Used to prevent the initial rogue queue values being used in loss calculations


        
    def toDevice(self, device):
        """
            Move trainable and stored tensors to the selected device.

            The pointer and saturation flag are only used on the CPU so kept there.
        """
        self.encoder = self.encoder.to(device)
        self.momentum = self.momentum.to(device)
        self.embeddingsQueue = self.embeddingsQueue.to(device)
        self.labelQueue = self.labelQueue.to(device)

        self.ptr = self.ptr.cpu()
        self.queSaturated = self.queSaturated.cpu()

    
    def forward(self, x):
        embeddings = self.encoder(x) # Embeddings used for optimisation
        momentumEmbedding = self.momentum(x).detach() # Momentum model to generate stable queue embeddings


        if self.queSaturated: ## Returns full queue as it doesn't have initial rogue values
            return embeddings, momentumEmbedding, self.embeddingsQueue, self.labelQueue
        
        ## Returns part of queue as it has rogue initial values
        return embeddings, momentumEmbedding, self.embeddingsQueue[0:self.ptr.item()], self.labelQueue[0:self.ptr.item()]
    

    def updateQueue(self, embedding, label):
        """
            FIFO queue behaviour -- newest replace the oldest embeddings once queue is full
        """
        start = self.ptr.item()
        batch = label.size(0)
        queLen = self.labelQueue.size(0)

        
        ## Standard replacement
        if (self.ptr.item() + batch) <= queLen:
            self.ptr += batch
            end = self.ptr.item()

            self.embeddingsQueue[start : end] = embedding
            self.labelQueue[start : end] = label



        # Wrap around -- split the insertion into two parts when batch crosses the end of queue
        else:
            if not self.queSaturated: # Cheaper to check than to re-assign
                self.queSaturated.fill_(torch.tensor(True, dtype=torch.bool))

            partionOne = queLen - start
            partionTwo = batch - partionOne

            self.embeddingsQueue[start :] = embedding[:partionOne]
            self.embeddingsQueue[: partionTwo] = embedding[partionOne:]

            self.labelQueue[start :] = label[:partionOne]
            self.labelQueue[: partionTwo] = label[partionOne:]

            self.ptr += batch
            self.ptr %= queLen



    def updateMomentum(self):
        """
            Momentum model update.

            Follows the main model using a scaled moving average rather than direct gradient updates.

            Reduces instability when embeddings are reused.
        """
        with torch.no_grad():
            for paramQ, paramM in zip(self.encoder.parameters(), self.momentum.parameters()):
                paramM.data = (paramM.data * self.m )+ (paramQ.data * (1 - self.m))

        
    def getDepolymentCheckpoint(self):
        return self.encoder.state_dict()

