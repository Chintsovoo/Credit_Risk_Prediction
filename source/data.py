from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "default_of_credit_card_clients.xls"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
SEED = 42

TARGET = "default"
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
PAY = [f"PAY_{i}" for i in range(1, 7)]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]


def load_raw():
    df = pd.read_excel(RAW_FILE, header=1)
    return df.rename(columns={"PAY_0": "PAY_1", "default payment next month": TARGET})


def clean(df):
    df = df.drop(columns="ID").drop_duplicates().reset_index(drop=True)
    df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3, 4]))
    df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2, 3]))
    return df


def add_features(df):
    df = df.copy()
    df["UTILIZATION"] = df["BILL_AMT1"] / df["LIMIT_BAL"]
    df["AVG_UTILIZATION"] = df[BILL].mean(axis=1) / df["LIMIT_BAL"]
    df["MAX_DELAY"] = df[PAY].max(axis=1).clip(lower=0)
    df["DELAY_COUNT"] = (df[PAY] > 0).sum(axis=1)
    return df


def load():
    return add_features(clean(load_raw()))


def split_xy(df):
    return df.drop(columns=TARGET), df[TARGET]


def preprocess(x):
    cat_cols = [c for c in CATEGORICAL if c in x.columns]
    num_cols = [c for c in x.columns if c not in cat_cols]
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])
