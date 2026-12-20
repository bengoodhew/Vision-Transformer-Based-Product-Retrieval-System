import sys
from pathlib import Path

from huggingface_hub import hf_hub_download


def downloadAssets(force=False):
    root = Path(__file__).resolve().parents[1]
    repo = "bengoodhew/vit-product-retrieval"

    assets = {
        "depModel.pt": root / "modelSetup/checkpoints",
        "depConfig.yaml": root / "modelSetup/configs",
        "embeddings.npy": root / "datasets/embeddedDataset",
        "itemIds.csv": root / "datasets/embeddedDataset",
        "metadata.json": root / "datasets/metadata"
    }

    for name, folder in assets.items():
        file = folder / name

        if not force and file.is_file() and file.stat().st_size > 0:
            continue

        folder.mkdir(parents=True, exist_ok=True)
        print("Downloading", name)
        hf_hub_download(repo_id=repo, filename=name, local_dir=folder, force_download=force)


if __name__ == "__main__":
    forceFlag = "--force" in sys.argv[1:]
    downloadAssets(force=forceFlag)