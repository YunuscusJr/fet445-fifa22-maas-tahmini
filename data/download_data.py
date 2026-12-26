"""OpenML ID 45012 (FIFA 22 Oyuncu Verisi) indirme ve doğrulama betiği.

Kullanım (depo kök dizininden):
    python data/download_data.py
"""

from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml

DATA_PATH = Path(__file__).resolve().parent / "fifa_openml_45012.csv"


def download_dataset(force: bool = False) -> Path:
    if DATA_PATH.exists() and not force:
        df = pd.read_csv(DATA_PATH)
        print(f"Veri seti zaten mevcut: {DATA_PATH.relative_to(Path.cwd())} ({df.shape[0]} satır × {df.shape[1]} sütun)")
        return DATA_PATH

    print("OpenML ID 45012 (fifa) indiriliyor...")
    dataset = fetch_openml(data_id=45012, as_frame=True)
    df = dataset.frame
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Kaydedildi: {DATA_PATH} ({df.shape[0]} satır × {df.shape[1]} sütun)")
    return DATA_PATH


if __name__ == "__main__":
    download_dataset()
