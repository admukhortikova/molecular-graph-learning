"""Download the public MoleculeNet BACE CSV from the upstream DeepChem location."""
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw" / "bace.csv"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Already exists: {DEST}")
        return
    try:
        urlretrieve(URL, DEST)
        print(f"Downloaded: {DEST}")
    except Exception:
        DEST.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
