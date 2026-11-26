from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"

for split in ["train", "val", "test"]:
    X = pd.read_parquet(DATA_DIR / f"X_{split}.parquet")
    y = pd.read_parquet(DATA_DIR / f"y_{split}.parquet").iloc[:, 0]

    print(f"\n--- {split.upper()} ---")
    print("Nombre de transactions :", len(X))
    print("Nombre de variables :", X.shape[1])
    print("Fraudes :", int(y.sum()))
    print("Taux de fraude :", round(y.mean() * 100, 4), "%")
    print("Valeurs manquantes :", int(X.isna().sum().sum()))
