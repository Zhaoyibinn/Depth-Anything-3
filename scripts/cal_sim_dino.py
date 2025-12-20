import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import pipeline

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def gather_image_paths(folder: Path) -> list[Path]:
    if not folder.exists():
        raise FileNotFoundError(folder)
    return [p for p in sorted(folder.iterdir()) if p.suffix.lower() in SUPPORTED_EXTENSIONS]


def build_pipeline(model_name: str):
    return pipeline(task="image-feature-extraction", model=model_name)


def extract_features(image_paths: list[Path], extractor, batch_size: int = 16) -> tuple[torch.Tensor, list[str]]:
    features = []
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        batch_images = []
        for path in batch_paths:
            with Image.open(path) as img:
                batch_images.append(img.convert("RGB"))
        batch_features = extractor(batch_images)
        for path, feat in zip(batch_paths, batch_features):
            arr = torch.tensor(feat)[0]
            features.append(arr.float())
    names = [path.name for path in image_paths]
    return torch.stack(features, dim=0), names


def plot_similarity(sim: np.ndarray, names: list[str], heatmap_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(sim, cmap="viridis", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, label="Cosine similarity")
    if len(names) <= 40:
        ticks = list(range(len(names)))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(names, rotation=90, fontsize=6)
        ax.set_yticklabels(names, fontsize=6)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title("Image similarity heatmap")
    plt.tight_layout()
    heatmap_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)


def compute_similarity_matrix(features: torch.Tensor) -> torch.Tensor:
    normalized = F.normalize(features, dim=1)
    return torch.matmul(normalized, normalized.transpose(0, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract DINO features for every image in a folder")
    parser.add_argument("--folder", type=str, help="Directory containing the images",default="data/milk_iphone_long/images")
    parser.add_argument(
        "--model",
        type=str,
        default="facebook/dinov3-vith16plus-pretrain-lvd1689m",
        help="DINO model checkpoint name",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size for the Hugging Face pipeline",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/dino_features",
        help="Directory to save the features",
    )
    # parser.add_argument(
    #     "--similarity-output",
    #     type=str,
    #     default="results/similarity_matrix.npy",
    #     help="Path to save the pairwise similarity matrix",
    # )
    parser.add_argument(
        "--heatmap-output",
        type=str,
        default="test_dino.png",
        help="Path to save the similarity heatmap image",
    )
    args = parser.parse_args()

    image_paths = gather_image_paths(Path(args.folder))
    extractor = build_pipeline(args.model)
    features_torch, names = extract_features(image_paths, extractor, batch_size=args.batch)
    image_features = features_torch.view(features_torch.size(0), -1)

    similarity_matrix = compute_similarity_matrix(image_features)
    plot_similarity(similarity_matrix.cpu().numpy(), names, Path(args.heatmap_output))



if __name__ == "__main__":
    main()

