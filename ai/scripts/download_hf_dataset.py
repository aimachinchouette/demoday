#!/usr/bin/env python3
"""
Download a dataset from Hugging Face and store it locally.

The script:
    1. Resolves the requested Hugging Face dataset revision to a commit SHA.
    2. Downloads the dataset using the Hugging Face datasets library.
    3. Saves the dataset in its native Hugging Face format.
    4. Exports each dataset split to CSV.
    5. Generates a metadata.json file containing dataset information.

Output structure:
    ai/
    ├── scripts/
    │   └── download_hf_dataset.py
    └── english_level_classification/
        └── data/
            └── raw/
                └── UniversalCEFR__cefr_sp_en/
                    ├── hf_dataset/
                    ├── train.csv
                    ├── test.csv
                    └── metadata.json

Usage examples:
    # Download all available splits
    python ai/scripts/download_hf_dataset.py UniversalCEFR/cefr_sp_en \
        --output-dir ai/english_level_classification/data/raw

    # Download only the training split
    python ai/scripts/download_hf_dataset.py UniversalCEFR/cefr_sp_en \
        --output-dir ai/english_level_classification/data/raw \
        --split train

    # Download a specific configuration
    python ai/scripts/download_hf_dataset.py DATASET_ID \
        --output-dir ai/english_level_classification/data/raw \
        --config CONFIG_NAME

    # Download a specific revision
    python ai/scripts/download_hf_dataset.py UniversalCEFR/cefr_sp_en \
        --output-dir ai/english_level_classification/data/raw \
        --revision main

    # Overwrite an existing local download
    python ai/scripts/download_hf_dataset.py UniversalCEFR/cefr_sp_en \
        --output-dir ai/english_level_classification/data/raw \
        --force

    # Display command help
    python ai/scripts/download_hf_dataset.py --help
"""

import argparse
import json
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import HfApi


def dataset_directory(repo_id: str, raw_dir: Path) -> Path:
    """
    Build a filesystem-safe local directory name from a Hugging Face repository ID.

    Args:
        repo_id:
            Hugging Face dataset repository ID.
            Example: UniversalCEFR/cefr_sp_en.

        raw_dir:
            Root directory where downloaded datasets are stored.

    Returns:
        Path to the local dataset directory.
    """
    name = re.sub(r"[^a-zA-Z0-9_-]", "__", repo_id)
    return raw_dir / name


def download_dataset(
    repo_id: str,
    output_dir: Path,
    config: str | None = None,
    split: str | None = None,
    revision: str = "main",
    force: bool = False,
):
    """
    Download a Hugging Face dataset and save it locally.

    Args:
        repo_id:
            Hugging Face dataset repository ID.
            Example: UniversalCEFR/cefr_sp_en.

        output_dir:
            Root directory where the downloaded dataset will be stored.
            A subdirectory named after the repository ID will be created.

        config:
            Optional dataset configuration name.
            Some repositories provide several configurations,
            for example different languages or subsets.
            If None, the default configuration is used.

        split:
            Optional dataset split to download.
            Examples: train, validation, test.
            If None, all available splits are downloaded.

        revision:
            Hugging Face repository revision to download.
            Can be a branch, tag or commit SHA.
            Defaults to "main".
            The resolved commit SHA is stored in metadata.json
            to ensure download reproducibility.

        force:
            If True, replaces an existing local dataset directory.
            If False, raises FileExistsError when the directory already exists.

    Output:
        - hf_dataset/: native Hugging Face dataset format.
        - *.csv: one CSV export per split.
        - metadata.json: repository, revision and dataset information.
    """
    output_dir = dataset_directory(repo_id, output_dir)

    if output_dir.exists() and not force:
        raise FileExistsError(f"{output_dir} already exists. Use --force to overwrite.")

    # Resolve the exact commit
    api = HfApi()
    info = api.dataset_info(repo_id, revision=revision)
    commit_sha = info.sha

    print(f"Dataset: {repo_id}")
    print(f"Revision: {commit_sha}")
    print(f"Config: {config or 'default'}")
    print(f"Split: {split or 'all'}")
    print(f"Output: {output_dir}")

    # Download from Hugging Face
    dataset = load_dataset(
        path=repo_id,
        name=config,
        split=split,
        revision=commit_sha,
    )

    # Normalize single split into DatasetDict
    if isinstance(dataset, Dataset):
        datasets = DatasetDict({split or "default": dataset})
    else:
        datasets = dataset

    # Create the output parent directory
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    # Use a temporary directory to avoid corrupting an existing download
    # if the download or export fails.
    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}_",
            dir=output_dir.parent,
        )
    )

    try:
        # Preserve original HF format and features
        datasets.save_to_disk(str(temp_dir / "hf_dataset"))

        # Export each split to CSV
        for split_name, split_data in datasets.items():
            csv_path = temp_dir / f"{split_name}.csv"
            split_data.to_csv(str(csv_path))
            print(f"Saved: {csv_path} ({len(split_data)} rows)")

        # Save metadata
        metadata = {
            "repository": repo_id,
            "revision": commit_sha,
            "config": config,
            "requested_split": split,
            "downloaded_at": datetime.now(UTC).isoformat(),
            "splits": {
                name: {
                    "rows": len(data),
                    "columns": data.column_names,
                    "features": str(data.features),
                }
                for name, data in datasets.items()
            },
        }

        with open(temp_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        # Replace the previous download only after everything succeeded
        if output_dir.exists():
            if not force:
                raise FileExistsError(
                    f"{output_dir} already exists. Use --force to overwrite."
                )
            shutil.rmtree(output_dir)

        temp_dir.rename(output_dir)

    except Exception:
        # Clean up temporary files if anything goes wrong
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise

    print(f"\nDownload complete: {output_dir}")


def main():
    """Parse command-line arguments and launch the download."""
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face dataset and save it locally.",
        epilog=(
            "Examples:\n"
            "  %(prog)s UniversalCEFR/cefr_sp_en "
            "--output-dir ai/english_level_classification/data/raw\n"
            "  %(prog)s UniversalCEFR/cefr_sp_en "
            "--output-dir ai/english_level_classification/data/raw --split train\n"
            "  %(prog)s UniversalCEFR/cefr_sp_en "
            "--output-dir ai/english_level_classification/data/raw --force"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "repo_id",
        help="Hugging Face dataset repository ID (e.g. UniversalCEFR/cefr_sp_en).",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root directory where the downloaded dataset will be stored.",
    )

    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Optional dataset configuration name. "
            "Defaults to the repository's default configuration."
        ),
    )

    parser.add_argument(
        "--split",
        default=None,
        help=(
            "Dataset split to download (e.g. train, validation, test). "
            "Defaults to all available splits."
        ),
    )

    parser.add_argument(
        "--revision",
        default="main",
        help=(
            "Hugging Face repository revision: branch, tag or commit SHA "
            "(default: main)."
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the local dataset directory if it already exists.",
    )

    args = parser.parse_args()

    download_dataset(
        repo_id=args.repo_id,
        output_dir=args.output_dir.expanduser().resolve(),
        config=args.config,
        split=args.split,
        revision=args.revision,
        force=args.force,
    )


if __name__ == "__main__":
    main()
