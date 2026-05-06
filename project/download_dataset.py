import os
import zipfile
import urllib.request

DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
ZIP_PATH = "smsspamcollection.zip"
EXTRACTED_FILE = "SMSSpamCollection"


def download_dataset():
    if os.path.exists(EXTRACTED_FILE):
        print(f"Dataset already exists: {EXTRACTED_FILE}")
        return

    print(f"Downloading SMS Spam Collection dataset from UCI ML Repository...")
    print(f"URL: {DATASET_URL}")

    try:
        urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
        print("Download complete. Extracting...")

        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(".")

        if os.path.exists(ZIP_PATH):
            os.remove(ZIP_PATH)

        if os.path.exists(EXTRACTED_FILE):
            print(f"Dataset ready: {EXTRACTED_FILE}")
        else:
            raise FileNotFoundError(
                "Extraction failed. Expected file 'SMSSpamCollection' not found."
            )
    except Exception as e:
        print(f"Download failed: {e}")
        print("\nManual download instructions:")
        print(f"1. Go to: {DATASET_URL}")
        print("2. Download the zip file")
        print("3. Extract 'SMSSpamCollection' to the project root directory")
        raise


if __name__ == "__main__":
    download_dataset()
    print("\nDataset downloaded successfully!")
    print("You can now train the model by running: python model.py")
