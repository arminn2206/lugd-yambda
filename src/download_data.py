"""Download Yambda-50M (flat format) from Hugging Face into data/raw/.

The raw files are not committed to Git: listens.parquet is about 369 MB,
above GitHub's 100 MB file limit. Run this script instead:

    pip install huggingface_hub
    python src/download_data.py
"""
import shutil

from huggingface_hub import hf_hub_download

from config import EVENT_TYPES, RAW


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for event in EVENT_TYPES:
        target = RAW / f"{event}.parquet"
        if target.exists():
            print(f"{event}: already present, skipping")
            continue
        path = hf_hub_download(
            repo_id="yandex/yambda",
            repo_type="dataset",
            filename=f"flat/50m/{event}.parquet",
        )
        shutil.copy(path, target)
        print(f"{event}: saved to {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
