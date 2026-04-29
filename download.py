import os
import zipfile
import requests
import argparse


def download_and_extract(args):
    """
    Downloads a dataset from a URL and extracts it from a ZIP archive.
    Skips the download if the target directory already exists.

    Args:
        args (argparse.Namespace): Parsed CLI arguments with the following fields:
            - url (str): URL of the ZIP file to download.
            - dataset_path (str): Expected path of the extracted dataset directory.
            - zip_file (str): Local filename to save the downloaded ZIP.
    """
    if os.path.exists(args.dataset_path):
        print(f"Dataset already exists at '{args.dataset_path}'. Skipping download.")
        return

    print(f"Downloading dataset from {args.url}...")
    response = requests.get(args.url, stream=True)
    response.raise_for_status()

    with open(args.zip_file, 'wb') as f:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                f.write(chunk)

    print(f"Extracting '{args.zip_file}'...")
    with zipfile.ZipFile(args.zip_file, "r") as zip_ref:
        zip_ref.extractall(".")

    print("Dataset ready.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and extract an audio dataset.")

    parser.add_argument(
        '--url',
        type=str,
        required=True,
        help="URL of the dataset ZIP file to download."
    )
    parser.add_argument(
        '--dataset_path',
        type=str,
        required=True,
        help="Path of the directory where the dataset will be extracted."
    )
    parser.add_argument(
        '--zip_file',
        type=str,
        required=True,
        help="Local filename to save the downloaded ZIP archive."
    )

    args = parser.parse_args()
    download_and_extract(args=args)