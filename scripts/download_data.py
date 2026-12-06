"""
scripts/download_data.py
------------------------
Downloads the three raw data files required by this project using the Kaggle CLI.

Prerequisites
-------------
1. Install the Kaggle CLI:
       pip install kaggle

2. Place your Kaggle API token at  ~/.kaggle/kaggle.json
   (get it from https://www.kaggle.com/settings -> API -> Create New Token).

3. Run this script from the repo root:
       python scripts/download_data.py

What this downloads
-------------------
File                        Kaggle dataset
--------------------------  ------------------------------------------
data/creditcard.csv         mlg-ulb/creditcardfraud
data/Fraud_Data.csv         vbinh002/fraud-ecommerce
data/IpAddress_to_Country.csv  vbinh002/fraud-ecommerce

After downloading, the data/ folder is git-ignored (.gitignore already
excludes it).  Do NOT commit these files.
"""

import os
import subprocess
import sys
import zipfile

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def run(cmd: list[str]) -> None:
    """Run a shell command, raising on non-zero exit."""
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    print(result.stdout)


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    print("\n=== Downloading creditcard.csv (mlg-ulb/creditcardfraud) ===")
    run([
        "kaggle", "datasets", "download",
        "-d", "mlg-ulb/creditcardfraud",
        "-p", DATA_DIR,
        "--unzip",
    ])
    # The unzipped file is already named creditcard.csv

    print("\n=== Downloading Fraud_Data.csv + IpAddress_to_Country.csv (vbinh002/fraud-ecommerce) ===")
    run([
        "kaggle", "datasets", "download",
        "-d", "vbinh002/fraud-ecommerce",
        "-p", DATA_DIR,
        "--unzip",
    ])
    # Unzipped files: Fraud_Data.csv, IpAddress_to_Country.csv

    print("\n=== Verifying files ===")
    expected = ["creditcard.csv", "Fraud_Data.csv", "IpAddress_to_Country.csv"]
    for fname in expected:
        path = os.path.join(DATA_DIR, fname)
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / 1_048_576
            print(f"  OK  {fname}  ({size_mb:.1f} MB)")
        else:
            print(f"  MISSING  {fname}  — check the Kaggle dataset name above")

    print("\nDone. Place transformed files (fraud_transformed.csv, credit_transformed.csv)")
    print("in data/ by running the EDA notebook: notebooks/EDA.ipynb")


if __name__ == "__main__":
    main()
