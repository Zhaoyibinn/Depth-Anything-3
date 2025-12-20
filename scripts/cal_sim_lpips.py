import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import lpips

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def gather_image_paths(folder: Path) -> list[Path]:
    if not folder.exists():
        raise FileNotFoundError(folder)
    return [p for p in sorted(folder.iterdir()) if p.suffix.lower() in SUPPORTED_EXTENSIONS]


def plot_similarity(sim: np.ndarray, names: list[str], heatmap_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(sim, cmap="viridis", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, label="LPIPS similarity")
    if len(names) <= 40:
        ticks = list(range(len(names)))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(names, rotation=90, fontsize=6)
        ax.set_yticklabels(names, fontsize=6)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title("LPIPS similarity heatmap")
    plt.tight_layout()
    heatmap_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)


def load_images(image_paths: list[Path], size: tuple[int, int] | None, device: torch.device) -> torch.Tensor:
    tensors = []
    for path in image_paths:
        with Image.open(path) as img:
            tensor = (torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1).contiguous().float() / 255.0) * 2.0 - 1.0
        if size is not None:
            tensor = F.interpolate(tensor.unsqueeze(0), size=size, mode="bilinear", align_corners=False)[0]
        tensors.append(tensor)
    return torch.stack(tensors, dim=0).to(device)


def compute_lpips_similarity(images: torch.Tensor, loss_fn, batch_size: int) -> torch.Tensor:
    num = images.shape[0]
    sim_matrix = torch.zeros((num, num), device=images.device)
    _, _, height, width = images.shape
    with torch.no_grad():
        for ref_start in range(0, num, batch_size):
            ref_end = min(num, ref_start + batch_size)
            ref_batch = images[ref_start:ref_end]
            for tar_start in range(0, num, batch_size):
                tar_end = min(num, tar_start + batch_size)
                tar_batch = images[tar_start:tar_end]
                repeated_ref = ref_batch.unsqueeze(1).expand(-1, tar_batch.size(0), -1, -1, -1)
                repeated_tar = tar_batch.unsqueeze(0).expand(ref_batch.size(0), -1, -1, -1, -1)
                repeated_ref = repeated_ref.reshape(-1, 3, height, width)
                repeated_tar = repeated_tar.reshape(-1, 3, height, width)
                distances = loss_fn(repeated_ref, repeated_tar).view(ref_batch.size(0), tar_batch.size(0))
                sim_matrix[ref_start:ref_end, tar_start:tar_end] = 1.0 - distances
    return (sim_matrix + sim_matrix.transpose(0, 1)) / 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare every image pair with LPIPS")
    parser.add_argument(
        "--folder",
        type=str,
        default="data/milk_iphone_long/images",
        help="Directory containing the images",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=512,
        help="Resize images to this square size before LPIPS",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run LPIPS on",
    )
    parser.add_argument(
        "--heatmap-output",
        type=str,
        default="test_lpips.png",
        help="Path to save the similarity heatmap",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for reference and target groups when computing LPIPS",
    )
    args = parser.parse_args()

    image_paths = gather_image_paths(Path(args.folder))
    device = torch.device(args.device)
    images = load_images(image_paths, size=(args.image_size, args.image_size), device=device)
    loss_fn_alex = lpips.LPIPS(net="alex").to(device)
    similarity_matrix = compute_lpips_similarity(images, loss_fn_alex, args.batch_size)



    names = [path.name for path in image_paths]
    plot_similarity(similarity_matrix.cpu().numpy(), names, Path(args.heatmap_output))


if __name__ == "__main__":
    main()

