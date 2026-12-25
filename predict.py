"""Оценка новых строк после локального выполнения этапа 5."""
import argparse
import joblib
import pandas as pd
from src.data import MODEL, validate


def predict(df, model_path=MODEL):
    x = validate(df)
    if not model_path.exists():
        raise FileNotFoundError("Сначала выполните python run_all.py")
    bundle = joblib.load(model_path)
    score = bundle["pipeline"].predict_proba(x)[:, 1]
    out = pd.DataFrame({"score": score, "flag": (score >= bundle["threshold"]).astype(int)})
    if "customer_id" in df:
        out.insert(0, "customer_id", df.customer_id.to_numpy())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("-o", "--output", default="predictions.csv")
    args = parser.parse_args()
    try:
        result = predict(pd.read_csv(args.input))
        result.to_csv(args.output, index=False)
        print(result.head().to_string(index=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
