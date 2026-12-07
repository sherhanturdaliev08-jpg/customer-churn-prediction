"""Download the IBM Telco Customer Churn dataset into ``data/telco_churn.csv``.

Source: IBM sample datasets (telco-customer-churn-on-icp4d repository on
GitHub). The same file is also published on Kaggle as
``WA_Fn-UseC_-Telco-Customer-Churn.csv`` (7043 rows, 21 columns).
The downloaded CSV is committed to the repository, so this script is only
needed to fetch a fresh copy.
"""

import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"
DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DATASET_URL, OUTPUT_PATH)
    print(f"Downloaded dataset to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
