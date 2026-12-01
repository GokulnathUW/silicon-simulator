"""Download folders from the Twin-2K-500 dataset."""

from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "LLM-Digital-Twin/Twin-2K-500"

# Top-level folders in the Twin-2K-500 dataset repo.
DATASET_FOLDERS = (
    "full_persona",
    "question_catalog_and_human_response_csv",
    "wave_split",
    "raw_data",
    "LLM_simulation_results",
)


def download_dataset_folder(folder: str, dest_dir: str | Path) -> Path:
    """Download one Twin-2K-500 folder into dest_dir and return its path.
    Raises:
        ValueError: if folder is not one of DATASET_FOLDERS.
    """

    # Check if the folder is valid
    if folder not in DATASET_FOLDERS:
        allowed = ", ".join(DATASET_FOLDERS)
        raise ValueError(f"Unknown folder {folder!r}. Expected one of: {allowed}")

    # Skip the download if the folder already exists
    dest = Path(dest_dir).expanduser().resolve()
    downloaded_path = dest / folder
    if downloaded_path.is_dir():
        return downloaded_path

    # Download the folder
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {folder} to {dest}")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=dest,
        allow_patterns=[f"{folder}/**"],
    )
    return downloaded_path
