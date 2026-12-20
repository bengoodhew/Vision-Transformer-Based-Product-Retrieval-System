# Vision Transformer-Based Product Recommendation System

An end-to-end computer vision and machine learning application for visual product retrieval, built using Vision Transformers, supervised contrastive learning and a custom inference pipeline deployed with a web frontend and a PostgreSQL database.

The project explores how metric learning can be used to retrieve visually similar products from a catalogue using an uploaded image. It covers dataset preparation, model development and experimentation through to GPU-accelerated inference, REST API development and database integration.

The final model achieved **77.81% Recall@5** across 30,643 images of 8,607 products in the Amazon Berkeley Objects test split. With two images per product, Recall@5 was **71.04%**.

[Running the Application](#running-the-application) · [Final Training Configuration](#final-training-configuration) · [Test Results](#final-abo-test-results) · [Sources and Licences](#sources-and-licences)

## Key Engineering Contributions

- **Custom PyTorch Training Pipeline** – Implemented a supervised contrastive loss and P-K batch sampler from scratch.
- **Vision Transformer Architecture** – Adapted ViT-Small for product retrieval using a custom projection head.
- **Contrastive Learning Research** – Implemented a label-aware adaptation of Momentum Contrast (MoCo) with a queue of 2,048 embeddings.
- **Extensive Experimentation** – Conducted approximately 40 experiments exploring hyperparameter tuning, dataset combinations, pretraining, fine-tuning and alternative training strategies.
- **Multi-Dataset Learning** – Combined Amazon Berkeley Objects (ABO) and Products-10K to investigate cross-domain retrieval and improve embedding generalisation.
- **Experiment Tracking** – Saved YAML configurations, model checkpoints, per-epoch JSON metrics, training graphs and experiment notes for comparison between runs.
- **Mobile Image Validation** – Collected 100 photographs of 50 physical products to evaluate retrieval under different lighting, backgrounds and camera angles.
- **Optimised Inference Pipeline** – Generated product catalogue embeddings offline and loaded them into GPU memory for efficient cosine similarity search.
- **Backend Development** – Built a FastAPI inference service with separate search and user-feedback endpoints.
- **Database Engineering** – Integrated PostgreSQL using SQLAlchemy to store image paths, ranked search results, query IDs and user feedback.
- **Full-Stack Application** – Developed a custom HTML, CSS and JavaScript frontend connected to the inference API.
- **Deployment** – Automated the download of the trained model and catalogue from Hugging Face on startup using Docker Compose.

## Application Overview

The application allows users to upload a photograph of a product and retrieve up to five visually similar products from a precomputed catalogue of **212,698 images across 60,237 products**.

Each result includes the product title from the catalogue metadata and a similarity score. Users can also submit a star rating to provide feedback on their search experience.

Uploaded images are saved locally. Each search, its ranked results and any feedback are linked by a unique query ID in PostgreSQL.

---

### Demo

The following search used a catalogue image of an Amazon Brand Solimo phone case for the iPhone XR. All five results featured the same design, each for a different phone.

| Rank | Phone case compatibility | Cosine similarity |
|---:|---|---:|
| 1 | Apple iPhone XR (Logo Cut) | 100.00% |
| 2 | Motorola Moto E (2nd Generation) | 94.87% |
| 3 | Meizu M2 Note | 94.43% |
| 4 | Motorola One Power | 94.33% |
| 5 | Huawei Honor 5c | 94.01% |

The example illustrates the distinction between visual similarity and product identity. All five cases share the same artwork, but only the first has the correct product ID. The [retrieval evaluation](#evaluation) uses the product ID to determine a correct match.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Vision model | ViT-Small/16, timm |
| Metric learning | Supervised Contrastive Learning |
| Contrastive experiments | Momentum Contrast (MoCo) |
| Custom training components | P-K Sampler, Supervised Contrastive Loss |
| Image processing | OpenCV, Pillow, torchvision |
| Numerical computing | NumPy |
| Data configuration | YAML |
| Experiment tracking | JSON, Matplotlib |
| Backend | FastAPI, Uvicorn |
| Database | PostgreSQL, SQLAlchemy |
| Frontend | HTML, CSS, JavaScript |
| Model hosting | Hugging Face |
| Containerisation | Docker, Docker Compose |

---

## System Architecture

The project consists of two main pipelines. Training and catalogue preparation take place offline, while the application processes individual search requests online.

### 1. Training and Catalogue Preparation

The training pipeline fine-tunes a Vision Transformer using supervised contrastive loss, P-K sampling and an optional MoCo queue. Training loss and validation Recall@1, Recall@5 and Recall@10 are recorded after each epoch.

The best checkpoint is selected using validation Recall@1. A separate export script extracts the trained encoder and generates a 256-dimensional embedding for each catalogue image. The embeddings and corresponding product IDs are saved in the same order so that each search result can be mapped back to its product listing.

### 2. Online Inference

```mermaid
flowchart TD
    A[Product image uploaded through the frontend] --> B[FastAPI search endpoint]
    B --> C[Image preprocessing and ViT inference]
    C --> D[Query embedding]
    D --> E[Cosine similarity search]
    F[Precomputed catalogue embeddings] --> E
    E --> G[Highest similarity per product ID]
    H[Product ID mapping] --> G
    G --> J[Ranked products]
    K[Catalogue metadata] --> J
    J --> L[Up to five results displayed on the frontend]
    B --> M[(PostgreSQL)]
    J --> M
    L --> N[Optional star rating]
    N --> O[FastAPI feedback endpoint]
    O --> M
```

---

## Model Architecture

### Vision Transformer

The final model uses a [ViT-Small/16 architecture](models/vitEncoder.py) implemented through the `timm` library.

The Vision Transformer acts as the feature extraction backbone. With the classification head removed, each 224 × 224 image produces a feature vector of length 384. A custom projection head maps these features into a compact embedding space optimised for similarity-based retrieval.

The projection head consists of four layers.

1. Linear projection from 384 to 512 features.
2. Layer normalisation.
3. GELU activation.
4. Linear projection to a 256-dimensional embedding.

The resulting embeddings represent product images in a shared feature space, where visually similar products can be identified using cosine similarity.

### Supervised Contrastive Learning

A custom [supervised contrastive loss](encoderTraining/src/losses/supConLoss.py) was implemented from scratch in PyTorch. Product IDs determine which images form positive and negative pairs.

- Different views of the same product form positive pairs, pulling their embeddings closer together.
- Images of different products form negative pairs, pushing their embeddings further apart.

This allows additional products to be indexed by generating embeddings for their images without retraining the model for each new product.

### Custom P-K Batch Sampler

With random sampling, a batch of 128 images from the full training dataset could contain 128 different products. This would leave every image without a positive pair.

A custom [P-K batch sampler](encoderTraining/src/data/ImageDataset.py) selects the products first, followed by a fixed number of images for each product. The final training configuration uses the following values.

- **P** – 64 different product identities.
- **K** – 2 images per product identity.
- **Batch size** – 128 images.

Excluding the image itself, each image in a full batch has one positive and 126 negatives.

A [batch size of 192](encoderTraining/experiments/8-increaseBatchTo192/notes.txt) was also tested, but 128 was the largest practical batch size on the available hardware. Increasing K from two to four at the same batch size would have halved the number of different products per batch. Many products also had only two images available.

---

## Model Development and Experimentation

Approximately 40 experiments were conducted to investigate the effect of hyperparameters, model configuration, dataset composition and training order on retrieval performance.

### Momentum Contrast (MoCo)

A custom [label-aware adaptation of Momentum Contrast](encoderTraining/src/models/moCoQueue.py) was developed to increase the number of embeddings available for comparison without increasing the training batch size.

The momentum encoder uses an exponential moving average of the main encoder weights. A queue stores 2,048 embeddings from previous batches. Storing the product labels alongside these embeddings allows additional views of the same product in the queue to be identified as positive examples.

Experiments 29 to 31 compared three momentum values. Experiment 32 used the same training configuration as experiment 31 with the queue excluded from the loss.

| Experiment | Momentum | Epochs recorded | Recall@1 at epoch 52 | Best Recall@1 |
|---|---:|---:|---:|---:|
| [29](encoderTraining/experiments/29-tunePreTrainConf) | 0.99 | 52 | 30.43% | 30.43% |
| [30](encoderTraining/experiments/30-tunePreTrainConf-lowerMomentum) | 0.9 | 53 | 15.70% | 15.70% |
| [31](encoderTraining/experiments/31-tunePreTrainConf-HigherMomentum) | 0.999 | 101 | 32.96% | 34.37% |
| [32](encoderTraining/experiments/32-tunePreTrainConf-noQueue) | Queue off | 500 | 35.72% | 41.84% |

Experiment 32 ran for considerably longer than the other three experiments. Epoch 52 was the last epoch recorded across all four runs, allowing a comparison at the same stage of training. At this point, standard supervised contrastive learning achieved 35.72% Recall@1 compared with 32.96% for the best performing MoCo configuration. The final model therefore used supervised contrastive loss without the queue.

### Hyperparameter Tuning and Training Strategies

Training strategies included fine-tuning on ABO and Products-10K individually, pretraining on one dataset before fine-tuning on the other and combining both datasets within a single training run. Other experiments explored backbone freezing, mixed precision, augmentation and longer training schedules.

| Experiment | Training approach | Best in-domain Recall@1 |
|---|---|---:|
| 27 | Freezing the ViT backbone and training the projection head | 3.98% |
| 28 | Initial product pretraining run | 43.54% |
| 33 | Continuing experiment 32 for another 1,500 epochs | 45.14% |
| 34 | Training for 2,000 epochs with less augmentation | 46.33% |

Training the projection head alone reduced the computational requirements but achieved only 3.98% Recall@1. The full ViT backbone was fine-tuned in the final training runs.

Experiment 34 achieved 46.33% Recall@1 on Products-10K. The validation dataset changed to ABO and the mobile photographs for experiments 35 and 36, so these scores cannot be compared directly with experiment 34.

### Experiment Tracking

The [experiment folders](encoderTraining/experiments) contain the YAML training configurations, per-epoch JSON metrics, training graphs and experiment notes. Two checkpoints are maintained locally during training.

- **`modelLatest.pt`** stores the most recent model state for continued training.
- **`modelBest.pt`** stores the model state with the highest validation Recall@1.

### Final Training Configuration

The final comparison investigated whether an additional stage of product pretraining improved retrieval performance when fine-tuning on ABO and Products-10K together.

- **[Experiment 35](encoderTraining/experiments/35-datasetMix-useAll)** loaded a previously trained product checkpoint before fine-tuning on both datasets.
- **[Experiment 36](encoderTraining/experiments/36-datasetMix-useAll-NoPreTrain)** started directly from the pretrained ViT weights supplied by `timm` and fine-tuned on the same combined dataset.

Both runs used the following [fine-tuning configuration](encoderTraining/experiments/35-datasetMix-useAll/config.yaml). The saved configuration for experiment 35 confirms that a checkpoint was loaded, although the source experiment was not recorded.

| Setting | Value |
|---|---|
| Optimiser | AdamW |
| Learning rate | 0.00001 |
| Weight decay | 0.001 |
| Supervised contrastive loss temperature | 0.07 |
| Batch | 64 products × 2 images |
| Momentum queue in the loss | Off |
| Mixed precision | bfloat16 |

Mixed precision training used bfloat16 after [earlier experiments with float16](encoderTraining/experiments/6-testAMP/notes.txt) produced NaN values in the backbone.

#### Pretraining Results

The training logs cover 20 epochs of fine-tuning for experiment 35 and 13 for experiment 36. For each run, the checkpoint with the highest ABO validation Recall@1 was also used for the mobile image comparison.

| Experiment | Selected epoch | Validation set | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---|---:|---:|---:|
| 35 | 17 | ABO | 41.55% | 63.35% | 70.89% |
| 36 | 12 | ABO | 35.85% | 58.75% | 67.67% |
| 35 | 17 | Mobile photographs | 76% | 86% | 91% |
| 36 | 12 | Mobile photographs | 62% | 82% | 89% |

On ABO, experiment 35 outperformed experiment 36 by **5.70 percentage points at Recall@1** and **4.60 percentage points at Recall@5**. On the mobile dataset, the correct product ranked first for 76 of the 100 photographs compared with 62. At Recall@5 the difference narrowed to four photographs.

Restricting the comparison to the first 13 fine-tuning epochs of each run gave a best ABO Recall@1 of 40.12% for experiment 35 and 35.85% for experiment 36. Experiment 35 also achieved a higher ABO Recall@5 at every one of the 13 epochs.

Starting directly from the `timm` weights removed an entire stage of training. The improvement across both validation datasets justified retaining the additional pretraining stage for the final model.

#### Final Checkpoint Selection

The [training statistics for experiment 35](encoderTraining/experiments/35-datasetMix-useAll/metrics.json) show that performance on the two validation datasets peaked at different stages of fine-tuning.

| Epoch | Training loss | ABO Recall@1 | ABO Recall@5 | Mobile Recall@1 | Mobile Recall@5 |
|---|---:|---:|---:|---:|---:|
| 1 | 2.035 | 36.89% | 57.58% | 83% | 93% |
| 17 | 1.082 | 41.55% | 63.35% | 76% | 86% |
| 20 | 1.031 | 40.40% | 62.81% | 70% | 81% |

Mobile Recall@5 peaked at 93% after the first epoch and fell to 86% by epoch 17. Over the same period, ABO Recall@5 increased from 57.58% to 63.35%. Training loss continued to decrease up to epoch 20, although retrieval performance declined on both validation sets.

**Experiment 35, epoch 17** achieved the highest Recall@1 on the larger ABO validation set. This checkpoint was used for the final test, catalogue generation and deployment.

---

## Datasets and Data Preparation

### Amazon Berkeley Objects (ABO)

ABO provides product images and associated listing metadata. It was used for training, validation and final testing. The application catalogue was generated from the ABO training split.

### Products-10K

[Products-10K](encoderTraining/src/data/loadProduct10k.py) introduced a second collection of products and visual characteristics. Its training split was combined with the ABO training split for the final fine-tuning stage.

The Products-10K test split was used for validation during development. Its results are therefore included in the experiment comparisons only.

### Data Preparation

The [data preparation pipeline](encoderTraining/src/data/loadData.py) matches images to product identities, removes repeated image paths and excludes products with fewer than two remaining images. Each dataset has its own range of label indices to prevent unrelated products from sharing a label during combined training.

ABO was split by product identity. This prevents different views of the same product from appearing in both training and testing. Checks on the saved mappings confirmed that the three splits shared no product IDs or image paths. Closely related product variants can still have distinct IDs.

| Saved ABO split | Products | Images |
|---|---:|---:|
| Training (70%) | 60,237 | 212,698 |
| Validation (20%) | 17,210 | 60,944 |
| Test (10%) | 8,607 | 30,643 |
| Total | 86,054 | 304,285 |

Training augmentations included random resized crops, horizontal flips, AugMix, colour jitter and random erasing. [SAM 2 masks](encoderTraining/scripts/genImageMasks.py) were also used to isolate products and position them on backgrounds from COCO, introducing variation beyond the plain backgrounds common in catalogue photography.

---

## Evaluation

### Recall@K

The model is evaluated using Recall@K, which measures the percentage of queries where at least one of the top K retrieved images has the same product ID as the query.

Each image is used as a query. The evaluation excludes the query image itself and ranks the remaining images by cosine similarity between normalised embeddings.

- **Recall@1** measures how often the highest-ranked image belongs to the correct product.
- **Recall@5** measures how often the correct product appears within the first five images.
- **Recall@10** measures how often the correct product appears within the first ten images.

### Real-World Mobile Image Evaluation

A separate collection of 100 photographs was captured using a mobile phone. The collection contains two photographs of each of 50 physical products, with variations in camera angle, lighting, background and image composition.

Each photograph was used as a query against the other 99 photographs. The objective was to retrieve the second photograph of the same physical product.

This collection served as an additional validation set. The selected checkpoint retrieved the correct photograph first in 76 searches and within the first five in 86 searches. These figures describe retrieval within the mobile collection. Searching the full application catalogue presents a different task.

### Final ABO Test Results

The final evaluation used the reserved 10% ABO test split containing **8,607 products and 30,643 images**. The [evaluation script](encoderTraining/scripts/evaluateTest.py) generated the embeddings once and evaluated two different selections of images from the same products.

| Views per product | Products | Queries | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|
| Two | 8,607 | 17,214 | 49.23% | 71.04% | 77.61% |
| All available (2–17) | 8,607 | 30,643 | 56.34% | 77.81% | 83.68% |

**Two views per product**

A fixed seed was used to sample two images per product, matching the number of views used during validation. Each query had one correct match amongst 17,213 candidate images. The model ranked this image first for 8,475 of the 17,214 queries.

**All available views**

The second evaluation included all available images for each test product, following the approach used to build the application catalogue. Another view of the correct product appeared in the first five results for **23,843 of the 30,643 queries**.

Recall@5 increased by 6.77 percentage points despite the addition of 13,429 images. A product with six photographs has five valid matches per query in this evaluation, compared with one in the two-view evaluation. It also contributes six queries to the overall score, giving products with more images a greater influence on the result.

Although validation and the two-view test both used two images per product, the validation set contained 34,400 sampled images per epoch. Each test query therefore had roughly half as many candidate images to search through.

Both tests rank individual images. The application groups images by product ID before displaying up to five distinct products.

---

## Deployment and Inference Engineering

The deployment pipeline separates model training from online inference. Catalogue embeddings are generated offline and loaded when the application starts.

This reduces the online workload to encoding the uploaded query image and comparing its embedding against the existing catalogue.

### Deployment Asset Preparation

The [export script](deployment/backend/scripts/deployModelFromExperiments.py) extracts the trained ViT backbone and projection head from `modelBest.pt`. The encoder runs in evaluation mode when generating both the catalogue and query embeddings. Changing the encoder weights requires regenerating the catalogue embeddings.

[Product metadata](deployment/backend/scripts/exctractMetadata.py) is extracted separately so that changes to the language or formatting of product titles do not require the images to be processed again.

| Asset | Location under `deployment/backend/` | Purpose |
|---|---|---|
| Model checkpoint | `modelSetup/checkpoints/depModel.pt` | Trained ViT and projection head weights |
| Model configuration | `modelSetup/configs/depConfig.yaml` | Projection head and embedding dimensions |
| Catalogue embeddings | `datasets/embeddedDataset/embeddings.npy` | Normalised catalogue image embeddings |
| Product ID mapping | `datasets/embeddedDataset/itemIds.csv` | Maps embedding indices to product IDs |
| Product metadata | `datasets/metadata/metadata.json` | Product titles and product types |

### Application Startup

Docker Compose starts PostgreSQL and waits for the database health check to pass. The backend then runs [downloadAssets.py](deployment/backend/scripts/downloadAssets.py) before starting FastAPI. Missing or empty deployment files are downloaded from [Hugging Face](https://huggingface.co/bengoodhew/vit-product-retrieval).

The application loads the model and catalogue embeddings into GPU memory, reads the product ID mapping and metadata into RAM and creates the required image storage directories.

Storing 212,698 embeddings with 256 float32 values each requires approximately 208 MiB. This allows the entire catalogue to remain in GPU memory and supports direct similarity computation using PyTorch without a separate vector search service.

### Similarity Search

1. The uploaded image is saved and assigned a unique query ID.
2. Image preprocessing matches the ABO catalogue pipeline using BGR channel order, resizing the shorter side to 256 pixels and taking a 224 × 224 centre crop before normalisation.
3. The ViT encoder generates a 256-dimensional query embedding.
4. The normalised query embedding is compared with the catalogue embeddings using matrix multiplication.
5. The highest-ranked image indices are mapped to product IDs. Each product retains its highest image similarity score.
6. The top five distinct products are matched to their metadata and returned to the frontend.

The initial implementation retrieved five images before removing duplicate product IDs. In the [phone case example](#demo), this returned only two products. The revised search starts with 20 images and doubles the number retrieved until five distinct products are available or the catalogue is exhausted.

The percentage shown beside each result is its cosine similarity multiplied by 100. It does not measure the probability of an exact match.

### Product Type Estimation

When the highest cosine similarity exceeds 0.7, the application uses the product type of the first result. Otherwise, product types appearing at least twice are ranked by their combined similarity scores. The category is omitted if no type qualifies.

Similar variants can influence the vote when the query has no close match. In one search, the 500 ml and 1 litre versions of the same flask appeared fourth and fifth. Their combined scores led to a prediction of `THERMOS` for a photograph of a makeup primer.

---

## Backend and Database

### FastAPI

The backend is implemented using [FastAPI](deployment/backend/src/main.py) and served through Uvicorn. It provides two primary endpoints.

**Search endpoint – `POST /search`**

The search endpoint accepts a single product image, saves it locally and creates a unique query ID. It generates the query embedding, performs the similarity search and stores the ranked product IDs and scores in PostgreSQL. The results and query ID are returned to the frontend.

**Review endpoint – `POST /satisfaction`**

The review endpoint accepts a user's star rating and associates it with the original search using the query ID.

### PostgreSQL and SQLAlchemy

PostgreSQL is used for persistent application data, with SQLAlchemy handling database interactions.

The database stores the following information for each search.

- Query ID, timestamp and uploaded image path.
- Retrieved product IDs, ranks and similarity scores.
- Optional user feedback.

This allows individual searches to be reviewed alongside the results presented to the user.

### Database Schema

The entity relationship diagram shows how the application links each search to its results and optional feedback.

```mermaid
erDiagram
    queries ||--o{ retrieval_results : returns
    queries ||--o| feedback : receives

    queries {
        integer id PK
        timestamp timestamp
        varchar image_path
    }
    retrieval_results {
        integer id PK
        integer query_id FK
        integer rank
        varchar product_id
        float similarity
    }
    feedback {
        integer id PK
        integer query_id FK
        integer rating
    }
```

[Inspect the database using Adminer](#database-access-with-adminer).

---

## Frontend

The frontend is built using custom HTML, CSS and JavaScript without a frontend framework.

Users can upload a product photograph, submit a search, view the ranked product titles and similarity scores and provide an optional star rating. The frontend communicates with the FastAPI backend using the search and feedback endpoints.

---

## Running the Application

The frontend, backend and PostgreSQL database run as separate Docker Compose services. The trained model and precomputed catalogue are downloaded automatically. Running the website requires no local Python environment, training checkpoints or original image datasets.

The supplied configuration requires Git, Docker with Compose and an NVIDIA GPU accessible to Docker.

### 1. Clone the Repository

```bash
git clone https://github.com/bengoodhew/Vision-Transformer-Based-Product-Retrieval-System.git
cd Vision-Transformer-Based-Product-Retrieval-System/deployment
```

### 2. Build and Start the Application

```bash
docker compose up --build
```


The initial build takes approximately 10 minutes on the development machine due to the size of the PyTorch and CUDA dependencies. Build time will vary depending on hardware and internet connection. Subsequent launches reuse cached Docker images and locally stored deployment assets. The backend downloads the [deployment assets](https://huggingface.co/bengoodhew/vit-product-retrieval) before loading the model and catalogue.

### 3. Open the Application

Once the backend logs show `Application startup complete`, open [http://localhost:3000](http://localhost:3000) and upload a product photograph.

### Database Access with Adminer

Docker Compose also starts Adminer at [http://localhost:3001](http://localhost:3001). To inspect a search, upload a photograph through the frontend, submit a star rating and log in to Adminer using the local demo settings below.

| Field | Value |
|---|---|
| System | PostgreSQL |
| Server | `db` |
| Username | `productuser` |
| Password | `productid_demo_password` |
| Database | `productdb` |

If `POSTGRES_PASSWORD` was set during database initialisation, use that password instead. Adminer is bound to localhost. The demo account can modify data, but the examples below only read it.

Select **SQL command** in Adminer and run each query separately.

#### Inspect the Latest Search

The following query returns the uploaded image path, ranked products, similarity scores and star rating for the most recent search. The `LEFT JOIN` retains the results when no rating has been submitted.

```sql
SELECT q.id AS query_id, q.timestamp, q.image_path,
       r.rank, r.product_id, r.similarity, f.rating
FROM queries AS q
JOIN retrieval_results AS r ON r.query_id = q.id
LEFT JOIN feedback AS f ON f.query_id = q.id
WHERE q.id = (
    SELECT id FROM queries
    ORDER BY timestamp DESC, id DESC
    LIMIT 1
)
ORDER BY r.rank;
```

#### Compare Similarity Scores by Rank

```sql
SELECT rank, AVG(similarity) AS average_similarity
FROM retrieval_results
GROUP BY rank
ORDER BY rank;
```

#### Count Ratings by Star Value

```sql
SELECT rating, COUNT(*) AS total_ratings
FROM feedback
WHERE rating IS NOT NULL
GROUP BY rating
ORDER BY rating;
```

Press `Ctrl+C` to stop the application. For subsequent runs, use `docker compose up` from the `deployment` directory. The downloaded files persist locally through Docker bind mounts. If a file is removed, the backend downloads it again on startup.

---

## Evaluation and Catalogue Generation

The following commands are separate from the application setup. Run them from the repository root in the training environment with the ABO images, saved dataset mappings and the experiment's `config.yaml` and `modelBest.pt` available.

The test script evaluates both ABO test configurations and saves the results under `encoderTraining/evaluationResults/`.

```bash
python encoderTraining/scripts/evaluateTest.py 35-datasetMix-useAll
```

The export script extracts the encoder and regenerates the deployment catalogue from the ABO training split.

```bash
python deployment/backend/scripts/deployModelFromExperiments.py 35-datasetMix-useAll
```

---

## Sources and Licences

| Source | Use in the project | Licence or terms |
|---|---|---|
| [ViT-Small/16, timm](https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k) | Pretrained backbone, fine-tuned with a custom 256-dimensional projection head | [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [Amazon Berkeley Objects](https://registry.opendata.aws/amazon-berkeley-objects/) (Collins et al., 2022) | Training and evaluation images, catalogue embeddings, product IDs and metadata extracted from the listings | [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Products-10K](https://products-10k.github.io/challenge.html) | Additional training images and validation during development | [Non-commercial research and education](https://products-10k.github.io/challenge.html) |

The [Hugging Face repository](https://huggingface.co/bengoodhew/vit-product-retrieval) contains the exported model and catalogue files. The original image datasets are excluded from the deployment download.
