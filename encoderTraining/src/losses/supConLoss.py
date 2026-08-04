import torch
from torch import nn


class supConLoss(nn.Module):
    """
        Supervised contrastive loss.

        Unlike standard contrastive learning, positive pairs are determined from the
        class labels rather than augmented views alone.

        An optional embedding queue can also be included, allowing comparisons
        against a much larger set of positives and negatives than are available
        within the current batch.
    """
    def __init__(self, temperature, withQueue = False):
        super().__init__()
        # Temperature controls how strongly similarity differences influence the softmax distribution.
        self.temp = temperature

        # Enables additional comparisons against the momentum queue.
        self.queue = withQueue

    def forward(self, inputs, labels, queueFeatures = None, queueLabels = None):
        inputs = nn.functional.normalize(inputs.float() , dim=-1)
        
        simMatrix = torch.matmul(inputs, inputs.T) / self.temp  # Pairwise cosine similarity between every embedding in the current batch.
        simMatrix = simMatrix.fill_diagonal_(-1e9)# Remove self similar.
        

        posMask = (labels[:, None] == labels[None, :]).float() # Positive mask identifies samples belonging to the same class.
        posMask = posMask.fill_diagonal_(0)# Remove self comparisons.


        if self.queue:
            # Extends the similarity matrix and positive mask with the queued embeddings.
            queueFeatures = nn.functional.normalize(queueFeatures , dim=-1)
            queueSim = torch.matmul(inputs, queueFeatures.T) / self.temp

            simMatrix = torch.cat([simMatrix, queueSim], dim = -1)

            posMaskQueue = (labels[:, None] == queueLabels[None, :]).float()
            posMask = torch.cat([posMask, posMaskQueue], dim = -1)

        # Compute similarities into log probabilities for contrastive optimisation
        logProb = simMatrix - torch.logsumexp(simMatrix, dim = -1, keepdim = True)

        # Samples without positives are ignored by clamping the denominator.
        loss = -(logProb*posMask).sum(1) / (posMask).sum(1).clamp(min=1)


        return loss.mean()
