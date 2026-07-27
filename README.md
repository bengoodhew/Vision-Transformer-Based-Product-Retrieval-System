# Vision Transformer Based Product Retrieval System

## Project Status

🚧 This project is currently under active development.

The goal is to build an end-to-end visual product retrieval system using:
- Vision Transformer (ViT) image embeddings
- supervised contrastive learning
- momentum contrast queue
- top-K nearest neighbour retrieval evaluation

The final objective is to learn a high-quality embedding space where visually and semantically similar products are located close together. I also intend to use the embeddings as input to a generative decoder to build a description of the product as well as the retrieval.


## Main Contributions

The primary focus of this project is implementing the complete retrieval pipeline rather than simply training a pretrained model.

#### Current work includes:

- custom supervised contrastive loss supporting queued positive and negative samples
- custom momentum contrast queue adapted for supervised contrastive learning
- configurable P-K batch sampler
- reusable experiment framework with logging and checkpointing
- retrieval evaluation using Recall@K metrics


## Technical Components

- Vision Transformer implementation
- Metric learning
- Supervised contrastive learning
- Representation learning
- Momentum contrast (MoCo)
- Custom PyTorch datasets and samplers
- Mixed precision training
- Efficient GPU memory optimisation
- Retrieval evaluation (Recall@K)
- Experiment tracking
- YAML-driven experimentation


# Overview

In the current state the project explores representation learning for product image retrieval.

Rather than training a classifier over a fixed set of products, the system learns a continuous embedding representation that can be used to retrieve similar products from an image query.

The current pipeline consists of:

1. Image preprocessing and dataset construction
2. Vision Transformer encoder
3. Projection into an embedding space
4. Supervised contrastive training
5. Embedding evaluation through top-K retrieval


This model was developed and trained on an NVIDIA RTX 5060 8GB GPU so there have been careful engineering decisions to work within limited GPU memory, including:
- Automatic Mixed Precision (BFloat16)
- MoCo queue to compensate for smaller batches
- VIT-small and 256 embedding dim
- Batched similarity computation
- k = 2 in P-K sampling -- we have more images but not worth reduced classes

## Why Representation Learning?

Traditional image classification learns decision boundaries between predefined classes.

Product retrieval faces two major challenges with this method:
1. The number of products is very large for a standard classification and the number of samples per class is too sparse to accurately train a model.
2. The system should generalise to products its not familiar with and suggest similar items rather than restructed to discrete classes.

Supervised contrastive learning was chosen as the training objective, encouraging semantically similar products to cluster while separating unrelated items.


---

# Methodology

## Vision Transformer Encoder

The retrieval system uses a Vision Transformer encoder to learn image representations suitable for similarity search.

Unlike classification, where the final embedding only needs to separate fixed classes, retrieval requires the embedding space to preserve similarity. The encoder is trained using supervised contrastive learning to achieve these embeddings.


## Supervised Contrastive Learning

The model is trained using supervised contrastive learning.

Images belonging to the same product/category are treated as positive pairs, while unrelated samples act as negatives.

The objective is to:
- bring similar products closer together,
- separate dissimilar products,
- create a more useful retrieval embedding space.




## Momentum Contrast Queue

Contrastive learning benefits from a large number of examples.

Since GPU memory limits the number of images that can be processed in a single batch, a momentum queue stores embeddings from previous iterations. This allows significantly more examples to contribute when computing the contrastive loss without increasing batch size.

Two models are used, the encoder we are training and a momentum model updated separately with a slow rolling average of the main encoder. This also allows very large queue sizes relative to batch sizes as the slow momentum model maintains the consistency between the queued embeddings.

### Extension to MoCo
Unlike standard MoCo we store the labels and can use the queued embeddings as positives not just negatives. 

This allows the queued embeddings to contribute as positive examples as well as negative, providing a much richer context with very little VRAM impact.



---

# Dataset

The system is currently being developed using the Amazon Berkeley Objects (ABO) dataset.

Dataset processing includes:
- filtering missing samples
- image-to-product mapping
- label indexing
- train/validation splitting
- P-K batch sampling for supervised contrastive learning

The system expects the `dataset` directory in the main project directory with `abo-images-small` and `abo-listings` inside.


# Training Configuration

Experiment settings are controlled through `config.yaml`.

Current configurable parameters include:

- embedding dimension
- epochs
- learning rate
- temperature
- momentum coefficient
- queue size
- batch sampling strategy
- mixed precision training
- checkpoint loading
- seed


---

# Results

Experiments are currently ongoing.

The best model achieves:
| Metric | Score |
| -- | -- |
|recall@k1 | 0.76 |
|recall@k5 | 0.87 |
|recall@k10 | 0.91 |

These results were achieved with a validation split of the ABO dataset with minimal augmentation. Test data is being reserved for the final evaluation.

The large improvement between recall@1 and recall@10 suggests the learned embedding space generally places semantically similar products close together. This is a promising sign for later development and it will be interesting to see how it does on real world phone-style images.

Recall@k1 remains the hardest as similar products will share very similar embeddings, which is generally good but we don't want to sacrifice the fine grain product understanding.

Different augmentation strategies will be explored to determine if in domain recall can be improved along with the domain shift to phone-style images.

Below is a graph of the training loss and validation recalls:

<img src="experiments/17-batchSize128-lr-0.00001-newEval/graph.png" width="500">


---



# Current Limitations

As development is ongoing, several areas remain to be explored:

- additional data augmentation strategies
- full parameter tuning
- performance of real world images of items
- optimisation of retrieval speed


---

# Future Work

Potential extensions include:

1. FAISS based large-scale retrieval
2. integration with an end-to-end search interface
3.  multimodal image-text product description generation
4. comparison with foundation vision models

As mentioned an additional objective is to investigate whether retrieval-optimised embeddings contain sufficient semantic information to support a generative decoder transform to generate descriptions of items. Training will be explored with the finalised embeddings from the VIT-encoder system and meta data from the ABO dataset.

This is based on the hypothesis that if a model can differentiate between products with an embedding, there could potentially be enough information to describe the item that created it.

Should retrieval-specific headings prove unsuitable for a generative task, the scope will shift either towards a more conventional retrieval augmented generation (RAG) architecture.
