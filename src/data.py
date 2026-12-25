from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
FILE = "Bank Customer Churn Prediction.csv"
DATA = ROOT / "data" / FILE
RESULTS = ROOT / "results"
MODEL = ROOT / "artifacts" / "churn_v1.joblib"
SOURCE = "gauravtopre/bank-customer-churn-dataset"
HASH = "90f6625c31bdfcb0cde3b94c4f3004e43795e382921d0a5be67c4bd490b38818"
SEED = 42
NUM = ["credit_score", "age", "tenure", "balance", "products_number",
       "credit_card", "active_member", "estimated_salary"]
FEATURES = NUM + ["country"]
COLUMNS = ["customer_id", *FEATURES, "gender", "churn"]


def snapshot():
    if not DATA.exists():
        url = "https://www.kaggle.com/api/v1/datasets/download/" + SOURCE
        try:
            with urlopen(Request(url, headers={"User-Agent": "kaggle-api/1.7"}), timeout=60) as response:
                raw = ZipFile(BytesIO(response.read())).read(FILE)
        except Exception as exc:
            raise RuntimeError(f"Скачайте CSV с Kaggle вручную и сохраните в {DATA}") from exc
    else:
        raw = DATA.read_bytes()
    if sha256(raw).hexdigest() != HASH:
        raise ValueError("Файл отличается от версии 1. Извлеките оригинальный CSV без пересохранения.")
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_bytes(raw)
    return pd.read_csv(BytesIO(raw))


def validate(df, training=False):
    required = COLUMNS if training else FEATURES
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError("Отсутствуют поля " + ", ".join(missing))
    if df.empty or df.columns.duplicated().any():
        raise ValueError("Пустая таблица или повтор названий полей")
    if training and (df.customer_id.isna().any() or not df.customer_id.is_unique):
        raise ValueError("Требуется уникальный customer_id без пропусков")
    if training and not df.churn.isin([0, 1]).all():
        raise ValueError("Ожидается churn 0 или 1")
    if df[FEATURES].isna().all(axis=1).any():
        raise ValueError("У клиента отсутствуют все признаки")
    for col in NUM:
        x = df[col].dropna()
        if x.empty:
            continue
        if not pd.api.types.is_numeric_dtype(x) or not np.isfinite(x).all():
            raise ValueError(f"{col} должен содержать конечные числа")
        if col not in ["balance", "estimated_salary"] and (x % 1 != 0).any():
            raise ValueError(f"{col} должен содержать целые числа")
        if col in ["active_member", "credit_card"] and not x.isin([0, 1]).all():
            raise ValueError(f"{col} должен принимать 0 или 1")
        if (x < (1 if col in ["age", "products_number"] else 0)).any():
            raise ValueError(f"Недопустимое значение {col}")
    if not df.age.dropna().between(18, 100).all():
        raise ValueError("Возраст вне диапазона проекта 18–100 лет")
    if not df.products_number.dropna().between(1, 4).all():
        raise ValueError("Число продуктов вне диапазона проекта 1–4")
    if (df.tenure > df.age).any():
        raise ValueError("Стаж превышает возраст")
    if not df.country.dropna().map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Укажите страну текстом")
    out = df[FEATURES].copy()
    out["country"] = out.country.map(lambda x: x.strip() if isinstance(x, str) else np.nan)
    return out


def split(df):
    validate(df, training=True)
    return train_test_split(df, test_size=0.2, stratify=df.churn, random_state=SEED)


if __name__ == "__main__":
    print("Размер таблицы", snapshot().shape)
