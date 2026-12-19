# Vision Transformer-Based Product Recommendation System

An end-to-end computer vision and machine learning application for visual product retrieval, built using Vision Transformers, supervised contrastive learning and a custom inference pipeline deployed with a web frontend and a SQL backend.

The project explores how metric learning can be used to generate meaningful visual embeddings and retrieve similar products from a catalogue using an uploaded image.

The complete system covers the machine learning lifecycle, from dataset preparation, custom model development and experimentation through to GPU-accelerated inference, REST API development, postgreSQL database integration and a web application.

## Key Engineering Contributions

This project demonstrates end-to-end machine learning and software engineering capabilities, including:

- **Custom PyTorch Training Pipeline:** Independently implemented a supervised contrastive loss and P-K batch sampler from scratch.
- **Vision Transformer Architecture:** Developed a ViT-Small-based embedding model with a custom projection head.
- **Contrastive Learning Research:** Implemented and experimented with a custom label aware adaptation of Momentum Contrast (MoCo) for a label wise embedding queue.
- **Extensive Experimentation:** Conducted approximately 40 experiments exploring hyperparameter tuning, dataset combinations, pretraining, fine-tuning and alternative training strategies.
- **Multi-Dataset Learning:** Combined Amazon Berkeley Objects (ABO) and Product 10K to investigate cross-domain retrieval and improve embedding generalisation.
- **Reproducible Experiment Tracking:** Built an experiment-management workflow saving YAML configurations, model checkpoints, per-epoch JSON metrics, training graphs and experiment notes.
- **Real-World Model Evaluation:** Evaluated retrieval using a custom dataset of 100 mobile photographs representing 50 physical products.
- **Optimised Inference Pipeline:** Generated product catalogue embeddings offline and loaded them into GPU memory for efficient cosine similarity search.
- **Backend Development:** Built a FastAPI inference service with separate search and user-feedback endpoints.
- **Database Engineering:** Integrated PostgreSQL using SQLAlchemy to persist uploaded images, search results, query IDs and user feedback.
- **Full-Stack Application:** Developed a custom HTML, CSS and JavaScript frontend connected to the inference API.
- **Deployment Preparation:** Implemented model extraction and catalogue preparation workflows, with Hugging Face-hosted deployment assets and Docker-based application setup.

## Application Overview

The application allows users to upload a photograph of a product and retrieve the five most visually similar products from a precomputed catalogue.

Each result includes a similarity score and the title from the product meta data. Users can also submit a star rating to provide feedback on their search experience.

All infernaces are stored along with results genorated and optional user feedback if given. This could be used for retraining later on with more domain spefic data.

---
### Demo

<!-- Add application screenshots or a demonstration GIF here -->

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Vision model | ViT-Small, timm |
| Metric learning | Supervised Contrastive Learning |
| Contrastive experiments | Momentum Contrast (MoCo) |
| Custom training components | P-K Sampler, Supervised Contrastive Loss |
| Image processing | Pillow, torchvision |
| Numerical computing | NumPy |
| Data configuration | YAML |
| Experiment tracking | JSON, Matplotlib |
| Backend | FastAPI, Uvicorn |
| Database | PostgreSQL, SQLAlchemy |
| Frontend | HTML, CSS, JavaScript |
| Model hosting | Hugging Face |
| Containerisation | Docker |

---



## System Architecture

The project consists of two main pipelines: an offline training and catalogue preparation pipeline, and an online inference application.

### 1. Training and Catalogue Preparation

A finetuning approach with a contrastive loss with optional MoCo style queue and PK sampling. Training loss and validation recall@1,5,10 are recorded for every epoch and the best model based on recall@1 is stored. With the saved config file experiments can be tracked throughout the life cycle of training decision making. The final approach used both ABO and Product10k for fine tuning with a contrastive loss as this was the best balance.

### 2. Online Inference

```mermaid
flowchart TD
    A[User Uploads Product Image] --> B[HTML / CSS / JavaScript Frontend]
    B --> C[FastAPI Search Endpoint]
    C --> D[Image Preprocessing]
    D --> E[ViT Model Inference]
    E --> F[Query Embedding]
    F --> G[Cosine Similarity Search]
    H[Precomputed Catalogue Embeddings] --> G
    G --> I[Top 5 Retrieved Products]
    I --> J[Product ID Mapping]
    J --> K[Product Metadata]
    K --> L[API Response]
    L --> B
    C --> M[PostgreSQL Database]
    L --> M
    B --> N[User Star Rating]
    N --> O[FastAPI Review Endpoint]
    O --> M
```

---

## Model Architecture

### Vision Transformer

The final model uses a ViT-Small architecture implemented through the `timm` library.

The Vision Transformer acts as the feature extraction backbone, learning visual representations from product images. A custom projection head maps these representations into a compact embedding space optimised for similarity-based retrieval.

The projection head consists of:

1. Layer Normalisation.
2. GELU activation.
3. Linear projection to a 256-dimensional embedding.

The resulting embeddings represent product images in a shared feature space, where visually similar products can be identified using cosine similarity.

### Supervised Contrastive Learning

Rather than training a conventional classification model, the project uses supervised contrastive learning to directly optimise the embedding space for image retrieval.

A custom supervised contrastive loss was implemented from scratch in PyTorch.

The objective is to:

- Pull embeddings belonging to the same product identity closer together.
- Push embeddings belonging to different product identities further apart.
- Learn discriminative visual representations suitable for nearest-neighbour retrieval.

### Custom P-K Batch Sampler

A custom P-K batch sampler was also implemented from scratch.

The final training configuration uses:

- **P:** 64 different product identities.
- **K:** 2 images per product identity.
- **Batch size:** 128 images.

This ensures every batch contains multiple examples of each sampled product, providing the positive and negative relationships required for supervised contrastive learning.

Implementing the sampler directly provided control over batch construction and aligned the training process with the requirements of the loss function. 

As the computer was limited in power this was the maximum batch size that was reasonable. Further experiments with larger batches and larger k would be interesting. 

---

## Model Development and Experimentation

A significant part of the project involved experimentation to identify effective training strategies and understand how different approaches affected retrieval performance and generalisation.

Approximately 40 experiments were conducted, exploring different hyperparameters, model configurations, dataset combinations and training strategies.

### Momentum Contrast (MoCo)

A custom label aware Momentum Contrast implementation was developed and evaluated as an alternative contrastive training approach. 

The implementation included:

- A momentum encoder.
- Exponential moving average updates between the encoders.
- A queue storing previously generated embeddings.
- Associated product labels for queued embeddings.
- Use of queued examples to construct positive and negative relationships.

This allowed experimentation with a larger collection of comparison embeddings than would otherwise fit within an individual training batch.

This approach improves domain-specific recall significantly on both ABO and Product10k but overspecialised and revealed cross domain relationships so wasn't used in the final model.

### Hyperparameter Tuning and Training Strategies

Experiments explored a range of training configurations and trade-offs, including:

- Training exclusively on ABO.
- Training exclusively on Product 10K.
- Combining ABO and Product 10K into one training dataset.
- Pretraining on ABO followed by fine-tuning on Product 10K.
- Pretraining on Product 10K followed by fine-tuning on ABO.
- Comparing different dataset combinations and training sequences.
- Comparing standard supervised contrastive learning against MoCo.
- Exploring different hyperparameters and training configurations.
- Evaluating the effect of dataset composition on cross-domain retrieval.

These experiments helped investigate the relationship between domain-specific performance and generalisation across different product-image distributions.

The final training approach combines ABO and Product 10K using supervised contrastive learning, allowing the model to learn from both datasets within a unified embedding space.

This approach was selected based on its overall performance across the evaluation domains, including the independently collected mobile-image dataset.

### Experiment Tracking

A custom experiment-tracking workflow was implemented to maintain reproducibility and make comparisons between experiments straightforward.

Each experiment saves:

- YAML configuration containing the training parameters.
- Best model checkpoint.
- Latest model checkpoint.
- Training and validation loss graphs.
- Recall@1, Recall@5 and Recall@10 graphs.
- JSON files containing per-epoch evaluation metrics.
- Optional notes documenting experimental changes and observations.

Validation embeddings are generated after every epoch, allowing Recall@K metrics to be calculated throughout training.

The best checkpoint is selected using validation Recall@1.

This approach makes it possible to compare training strategies, revisit previous experiments and track the effect of individual changes throughout development.

---

## Datasets and Data Preparation

The project uses two product-image datasets.

### Amazon Berkeley Objects (ABO)

ABO provides a large collection of product images and associated product metadata.

It was used as one of the primary sources of product identities and images for training and retrieval evaluation.

### Product 10K

Product 10K provides an additional product-image dataset, introducing a different collection of products and visual characteristics.

It was incorporated into the training pipeline to explore multi-dataset learning and improve the diversity of the learned embedding space.

### Data Preparation

The data preparation pipeline includes:

- Filtering missing or invalid image samples.
- Mapping images to their corresponding product identities.
- Generating consistent label indices.
- Combining datasets into a unified training structure.
- Creating product-level training, validation and test splits.
- Preparing datasets for the custom P-K sampler.

The data is split by product identity rather than individual image, ensuring that images belonging to the same product cannot appear across different splits.

| Dataset split | Percentage |
|---|---:|
| Training | 70% |
| Validation | 20% |
| Test | 10% |

Training uses extensive image augmentation and random cropping to expose the model to variations in image composition, positioning and appearance.

Inference uses deterministic preprocessing with resizing and centre cropping to ensure consistent embedding generation.

---

## Evaluation

### Recall@K

The model is evaluated using Recall@K, a retrieval metric measuring whether the correct product appears within the top K retrieved results.

The following metrics are calculated:

- **Recall@1:** Correct product appears as the highest-ranked result.
- **Recall@5:** Correct product appears within the top five results.
- **Recall@10:** Correct product appears within the top ten results.

These metrics are calculated using cosine similarity between normalised image embeddings.

### Real-World Mobile Image Evaluation

In addition to dataset-based evaluation, a separate collection of photographs was captured using a mobile phone.

The collection contains:

- 50 physical products.
- Two photographs of each product.
- 100 photographs in total.

The purpose of this evaluation is to investigate how well the learned embeddings handle real-world product photography, including changes in camera angle, lighting, background and image composition.

Each photograph is embedded using the trained model and used as a query against the other photographs in the collection.

The query image itself is excluded from the candidate results. The objective is to retrieve the other photograph of the same physical product.

This provides an additional evaluation domain beyond the original catalogue datasets and demonstrates the application of the model to images captured outside the training environment.

### Results

Final evaluation metrics will be added following the final training and evaluation run.

| Evaluation domain | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| ABO | X | X | X |
| Product 10K | X | X | X |
| Mobile phone images | X | X | X |

---

## Deployment and Inference Engineering

The deployment pipeline separates model training from online inference.

Instead of generating embeddings for the entire product catalogue whenever a search is performed, catalogue embeddings are generated offline and loaded when the application starts.

This reduces the online workload to encoding the uploaded query image and comparing its embedding against the existing catalogue.

### Deployment Asset Preparation

A separate extraction process prepares the trained model for deployment.

The deployment assets consist of:

| Asset | Format | Purpose |
|---|---|---|
| Model checkpoint | PyTorch | Trained ViT and projection head weights |
| Model configuration | YAML | Model architecture and inference configuration |
| Catalogue embeddings | NumPy (`.npy`) | Precomputed product embeddings |
| Product ID mapping | CSV | Maps embedding indices to product IDs |
| Product metadata | JSON | Maps product IDs to product descriptions and metadata |

The catalogue embeddings are generated using the deployment model and stored separately from the training checkpoints.

### Application Startup

During application startup:

1. The deployment model is initialised and loaded onto the GPU.
2. Precomputed catalogue embeddings are loaded from NumPy files.
3. Embeddings are converted into PyTorch tensors and moved into GPU memory.
4. The product ID mapping is loaded.
5. Product metadata is loaded into RAM.
6. Required image storage directories are created.
7. The PostgreSQL database is initialised and connected.


Keeping catalogue embeddings in GPU memory avoids repeatedly loading them for individual searches.

### Similarity Search

When a user uploads an image:

1. The uploaded image is validated and saved.
2. The image is preprocessed using the deployment transformations.
3. The ViT model generates a 256-dimensional query embedding.
4. The query embedding is normalised.
5. Cosine similarity is calculated against the precomputed catalogue embeddings.
6. The highest-scoring five products are selected.
7. Embedding indices are mapped to product IDs.
8. Product metadata is retrieved and included in the API response.

FAISS was not required for this implementation because the catalogue size was suitable for direct similarity computation using PyTorch on the GPU.

---

## Backend and Database

### FastAPI

The backend is implemented using FastAPI and served through Uvicorn.

It provides two primary endpoints.

**Search endpoint**

Accepts a single uploaded product image and:

- Saves the image to the application storage directory.
- Generates the query embedding.
- Performs similarity search against the catalogue.
- Retrieves the top-five product matches.
- Creates a unique query ID.
- Stores the search and retrieval response in PostgreSQL.
- Returns the results and query ID to the frontend.

**Review endpoint**

Accepts a user's star-rating feedback and associates it with the original search using the query ID.

This allows feedback to be stored against individual retrieval requests.

### PostgreSQL and SQLAlchemy

PostgreSQL is used for persistent application data, with SQLAlchemy handling database interactions.

The database stores:

- User information.
- Search query IDs.
- Uploaded image paths.
- Retrieved product results.
- Optional user feedback.

The feedback mechanism provides a foundation for analysing user satisfaction and potentially incorporating feedback into future model-development workflows.

---

## Frontend

The frontend is built using custom HTML, CSS and JavaScript without a frontend framework.

It communicates with the FastAPI backend to provide an interactive image retrieval experience.

The interface supports:

- Uploading a product photograph.
- Submitting an image search.
- Displaying the five highest-ranked products.
- Displaying similarity scores.
- Submitting an optional star rating.

The frontend and backend run as separate services, with a single startup script used to launch both.

---


## Running the Application

The demo is designed to allow users to clone the repository, download the deployment assets and launch the application locally.

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-name>
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download deployment assets

```bash
python demo.py
```

This downloads the trained model, deployment configuration, precomputed catalogue embeddings, product ID mapping and metadata from Hugging Face.

### 4. Configure the database

Configure the PostgreSQL connection using the supplied environment configuration.

### 5. Build and start the application

```bash
docker compose up --build
```

### 6. Open the application

Once the containers have started, open the locally hosted frontend in your browser.

Upload a product photograph to perform a similarity search and explore the retrieved results.

---
