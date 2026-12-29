import argparse

import joblib
import pandas as pd

from data import MODEL_DIR, RESULT_DIR


def main():
    p = argparse.ArgumentParser(description="Зээлийн эрсдэл тооцох")
    p.add_argument("--file", default=RESULT_DIR / "test_customers.csv")
    p.add_argument("--n", type=int, default=20)
    args = p.parse_args()

    saved = joblib.load(MODEL_DIR / "best_model.joblib")
    df = pd.read_csv(args.file).head(args.n)
    prob = saved["pipeline"].predict_proba(df.drop(columns="default", errors="ignore"))[:, 1]
    out = df[["LIMIT_BAL", "AGE", "PAY_1", "MAX_DELAY"]].copy()
    out["магадлал_%"] = (100 * prob).round(1)
    out["таамаг"] = ["Эрсдэлтэй" if v >= saved["threshold"] else "Хэвийн" for v in prob]
    if "default" in df:
        out["бодит"] = df["default"].map({1: "Төлөөгүй", 0: "Төлсөн"})
    print(f"Загвар: {saved['name']}, босго: {saved['threshold']:.6f}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
