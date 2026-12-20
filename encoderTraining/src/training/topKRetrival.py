import torch


class TopKRetrieval():
    """
        Top-k retrieval evaluator for embedding models.

        Collects embeddings and labels during evaluation, then evaluates retrieval performance across the complete evaluation dataset.

        Similarity search is performed using cosine similarity.
    """
    def __init__(self, k = 1, batchSize = 512, name = None, device = None):
        super().__init__()

        self.k = k
        self.batchSize = batchSize
        self.name = name

        self.device = device

        self.embeddings = None
        self.labels = None
        self.initBuffers()


    def getName(self):
        """
            Returns metric name used by logger.
        """
        if self.name is not None:
            return f"{self.name}-top{self.k}k"
        
        return f"top{self.k}k"


    def initBuffers(self):
        """
            Reset stored evaluation embeddings and labels.
        """
        self.embeddings = torch.tensor([], device = self.device)
        self.labels = torch.tensor([], device = self.device)


    def step(self, embedding, label):
        """
            Store embeddings and labels from an evaluation batch.
        """
        self.embeddings = torch.cat((self.embeddings, embedding.detach()))
        self.labels = torch.cat((self.labels, label.detach()))

    
    def eval(self):
        """
            Calculate top-k retrieval recall.

            Similarity calculations are performed in batches to reduce memory usage while comparing against the full evaluation embedding set.
        """
        embeddingNorm = torch.nn.functional.normalize(self.embeddings, dim=-1)

        topIdxs = torch.empty((0, self.k), device=self.device, dtype=torch.long)
        
        for i in range(0, embeddingNorm.size(0), self.batchSize):
            embeddingBatch = embeddingNorm[i : i+self.batchSize]

            simMatrix = torch.matmul(embeddingBatch, embeddingNorm.T)
            simMatrix[:, i:i + embeddingBatch.size(0)].fill_diagonal_(float("-inf")) # Remove the self similar from retrieval results.
            
            _, batchIdxs = torch.topk(simMatrix, k = self.k, dim=-1)

            topIdxs = torch.cat((topIdxs, batchIdxs))
        
        retrievedLabels = self.labels[topIdxs]
        labels = self.labels.unsqueeze(1)

        score = (retrievedLabels == labels).any(dim=-1).float().mean()

        self.initBuffers()
        
        return score