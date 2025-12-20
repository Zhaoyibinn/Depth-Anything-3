import argparse
from pathlib import Path


def main(folder: Path, interval: int, dry_run: bool) -> None:
    if interval < 0:
        raise ValueError("interval must be non-negative")
    files = sorted([p for p in folder.iterdir() if p.is_file()])
    if not files:
        print(f"No files found in {folder}")
        return

    keep_every = interval + 1
    removed = []
    for idx, path in enumerate(files):
        if idx % keep_every != 0:
            removed.append(path)

    if not removed:
        print("Nothing to delete; interval too large")
        return

    print(
        f"Dry run: {dry_run}. Will delete {len(removed)} of {len(files)} files (keep 1 every {keep_every})."
    )
    for path in removed:
        if dry_run:
            print(f"Would delete {path}")
            continue
        path.unlink()
        print(f"Deleted {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keep one image every (n+1) files inside a folder and delete the rest."
    )
    parser.add_argument(
        "--folder",
        type=str,
        default="data/milk_iphone_long copy/images",
        nargs="?",
        help="Target folder containing the images",
    )
    parser.add_argument(
        "--n",
        "--interval",
        dest="interval",
        type=int,
        required=True,
        help="Number of files to skip between kept files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show which files would be removed without deleting",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not Path(args.folder).exists():
        raise FileNotFoundError(args.folder)
    main(Path(args.folder), args.interval, args.dry_run)
