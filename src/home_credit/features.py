"""Feature engineering on the seven Home Credit tables.

The aggregations follow the public Kaggle kernel "LightGBM with Simple Features"
(Aguiar, 2018), which the original project also used. This version reads every
table in full (no row limit) and keeps memory low enough for a laptop with 8 GB
of RAM: numeric columns are stored as float32 and each table is aggregated, joined
and released before the next one is read.

Usage, from the repository root::

    python -m src.home_credit.features
"""

from __future__ import annotations

import gc
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_FILE = PROCESSED_DIR / "features.parquet"

ID_COL = "SK_ID_CURR"
TARGET = "TARGET"
#: Value used by Home Credit for "not applicable" day counts.
DAYS_NA = 365243


@contextmanager
def timer(title: str) -> Iterator[None]:
    """Print the time spent in a block."""
    start = time.time()
    yield
    print(f"{title}: {time.time() - start:,.0f} s", flush=True)


def read_table(name: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read one Kaggle CSV file and store its float columns as float32."""
    df = pd.read_csv(raw_dir / f"{name}.csv")
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype(np.float32)
    return df


def one_hot_encoder(
    df: pd.DataFrame, nan_as_category: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode the object columns; return the frame and the new column names."""
    original = list(df.columns)
    categorical = list(df.select_dtypes(include=["object", "string"]).columns)
    df = pd.get_dummies(df, columns=categorical, dummy_na=nan_as_category, dtype=np.uint8)
    return df, [c for c in df.columns if c not in original]


def _flatten(agg: pd.DataFrame, prefix: str) -> pd.DataFrame:
    agg.columns = pd.Index([f"{prefix}_{col}_{stat.upper()}" for col, stat in agg.columns])
    return agg


def application(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Application table (train and Kaggle test) with ratio features."""
    train = read_table("application_train", raw_dir)
    test = read_table("application_test", raw_dir)
    df = pd.concat([train, test], ignore_index=True)
    del train, test

    for col in ["CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY"]:
        df[col], _ = pd.factorize(df[col])
    df, _ = one_hot_encoder(df, nan_as_category=False)

    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(DAYS_NA, np.nan)
    df["DAYS_EMPLOYED_PERC"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    df["INCOME_CREDIT_PERC"] = df["AMT_INCOME_TOTAL"] / df["AMT_CREDIT"]
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]
    df["ANNUITY_INCOME_PERC"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["PAYMENT_RATE"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]
    return df.set_index(ID_COL)


def bureau_and_balance(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Credits reported by other institutions, with their monthly balance."""
    bb, bb_cat = one_hot_encoder(read_table("bureau_balance", raw_dir))
    bb_aggregations = {"MONTHS_BALANCE": ["min", "max", "size"], **{c: ["mean"] for c in bb_cat}}
    bb_agg = bb.groupby("SK_ID_BUREAU").agg(bb_aggregations)
    bb_agg.columns = pd.Index([f"{col}_{stat.upper()}" for col, stat in bb_agg.columns])
    del bb
    gc.collect()

    bureau, bureau_cat = one_hot_encoder(read_table("bureau", raw_dir))
    bureau = bureau.join(bb_agg, how="left", on="SK_ID_BUREAU").drop(columns="SK_ID_BUREAU")
    del bb_agg
    gc.collect()

    num_aggregations = {
        "DAYS_CREDIT": ["min", "max", "mean", "var"],
        "DAYS_CREDIT_ENDDATE": ["min", "max", "mean"],
        "DAYS_CREDIT_UPDATE": ["mean"],
        "CREDIT_DAY_OVERDUE": ["max", "mean"],
        "AMT_CREDIT_MAX_OVERDUE": ["mean"],
        "AMT_CREDIT_SUM": ["max", "mean", "sum"],
        "AMT_CREDIT_SUM_DEBT": ["max", "mean", "sum"],
        "AMT_CREDIT_SUM_OVERDUE": ["mean"],
        "AMT_CREDIT_SUM_LIMIT": ["mean", "sum"],
        "AMT_ANNUITY": ["max", "mean"],
        "CNT_CREDIT_PROLONG": ["sum"],
        "MONTHS_BALANCE_MIN": ["min"],
        "MONTHS_BALANCE_MAX": ["max"],
        "MONTHS_BALANCE_SIZE": ["mean", "sum"],
    }
    cat_aggregations = {c: ["mean"] for c in bureau_cat}
    cat_aggregations.update({f"{c}_MEAN": ["mean"] for c in bb_cat})

    agg = _flatten(bureau.groupby(ID_COL).agg({**num_aggregations, **cat_aggregations}), "BURO")
    for status, prefix in [("Active", "ACTIVE"), ("Closed", "CLOSED")]:
        subset = bureau[bureau[f"CREDIT_ACTIVE_{status}"] == 1]
        agg = agg.join(_flatten(subset.groupby(ID_COL).agg(num_aggregations), prefix))
    del bureau
    gc.collect()
    return agg


def previous_applications(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Previous Home Credit applications of the client."""
    prev, cat_cols = one_hot_encoder(read_table("previous_application", raw_dir))
    for col in [
        "DAYS_FIRST_DRAWING",
        "DAYS_FIRST_DUE",
        "DAYS_LAST_DUE_1ST_VERSION",
        "DAYS_LAST_DUE",
        "DAYS_TERMINATION",
    ]:
        prev[col] = prev[col].replace(DAYS_NA, np.nan)
    prev["APP_CREDIT_PERC"] = prev["AMT_APPLICATION"] / prev["AMT_CREDIT"]

    num_aggregations = {
        "AMT_ANNUITY": ["min", "max", "mean"],
        "AMT_APPLICATION": ["min", "max", "mean"],
        "AMT_CREDIT": ["min", "max", "mean"],
        "APP_CREDIT_PERC": ["min", "max", "mean", "var"],
        "AMT_DOWN_PAYMENT": ["min", "max", "mean"],
        "AMT_GOODS_PRICE": ["min", "max", "mean"],
        "HOUR_APPR_PROCESS_START": ["min", "max", "mean"],
        "RATE_DOWN_PAYMENT": ["min", "max", "mean"],
        "DAYS_DECISION": ["min", "max", "mean"],
        "CNT_PAYMENT": ["mean", "sum"],
    }
    cat_aggregations = {c: ["mean"] for c in cat_cols}

    agg = _flatten(prev.groupby(ID_COL).agg({**num_aggregations, **cat_aggregations}), "PREV")
    for status, prefix in [("Approved", "APPROVED"), ("Refused", "REFUSED")]:
        subset = prev[prev[f"NAME_CONTRACT_STATUS_{status}"] == 1]
        agg = agg.join(_flatten(subset.groupby(ID_COL).agg(num_aggregations), prefix))
    del prev
    gc.collect()
    return agg


def pos_cash(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Monthly balance of previous point-of-sale and cash loans."""
    pos, cat_cols = one_hot_encoder(read_table("POS_CASH_balance", raw_dir))
    aggregations = {
        "MONTHS_BALANCE": ["max", "mean", "size"],
        "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max", "mean"],
        **{c: ["mean"] for c in cat_cols},
    }
    agg = _flatten(pos.groupby(ID_COL).agg(aggregations), "POS")
    agg["POS_COUNT"] = pos.groupby(ID_COL).size()
    del pos
    gc.collect()
    return agg


def installments_payments(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Repayment history of previous Home Credit loans."""
    ins, cat_cols = one_hot_encoder(read_table("installments_payments", raw_dir))
    ins["PAYMENT_PERC"] = ins["AMT_PAYMENT"] / ins["AMT_INSTALMENT"]
    ins["PAYMENT_DIFF"] = ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]
    ins["DPD"] = (ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]).clip(lower=0)
    ins["DBD"] = (ins["DAYS_INSTALMENT"] - ins["DAYS_ENTRY_PAYMENT"]).clip(lower=0)

    aggregations = {
        "NUM_INSTALMENT_VERSION": ["nunique"],
        "DPD": ["max", "mean", "sum"],
        "DBD": ["max", "mean", "sum"],
        "PAYMENT_PERC": ["max", "mean", "sum", "var"],
        "PAYMENT_DIFF": ["max", "mean", "sum", "var"],
        "AMT_INSTALMENT": ["max", "mean", "sum"],
        "AMT_PAYMENT": ["min", "max", "mean", "sum"],
        "DAYS_ENTRY_PAYMENT": ["max", "mean", "sum"],
        **{c: ["mean"] for c in cat_cols},
    }
    agg = _flatten(ins.groupby(ID_COL).agg(aggregations), "INSTAL")
    agg["INSTAL_COUNT"] = ins.groupby(ID_COL).size()
    del ins
    gc.collect()
    return agg


def credit_card_balance(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Monthly balance of previous credit cards."""
    cc, _ = one_hot_encoder(read_table("credit_card_balance", raw_dir))
    cc = cc.drop(columns="SK_ID_PREV")
    agg = _flatten(cc.groupby(ID_COL).agg(["min", "max", "mean", "sum", "var"]), "CC")
    agg["CC_COUNT"] = cc.groupby(ID_COL).size()
    del cc
    gc.collect()
    return agg


def build_features(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Join the application table with the aggregates of the six other tables.

    One row per client of ``application_train`` (``TARGET`` filled) and of
    ``application_test`` (``TARGET`` missing). Infinite ratios are set to NaN.
    """
    with timer("application"):
        df = application(raw_dir)
    steps = [
        ("bureau and bureau_balance", bureau_and_balance),
        ("previous_application", previous_applications),
        ("POS_CASH_balance", pos_cash),
        ("installments_payments", installments_payments),
        ("credit_card_balance", credit_card_balance),
    ]
    for title, step in steps:
        with timer(title):
            agg = step(raw_dir).astype(np.float32)
            df = df.join(agg, how="left")
            del agg
            gc.collect()

    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype(np.float32)
    df = df.replace([np.inf, -np.inf], np.nan)
    # LightGBM and the API need plain column names.
    df.columns = [_clean_name(c) for c in df.columns]
    return df.reset_index()


def _clean_name(name: str) -> str:
    out = "".join(ch if ch.isalnum() else "_" for ch in str(name))
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def main() -> None:
    """Build ``data/processed/features.parquet`` from the raw CSV files."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with timer("Total"):
        df = build_features()
    df.to_parquet(FEATURES_FILE, index=False)
    labelled = df[TARGET].notna().sum()
    print(f"{len(df):,} clients ({labelled:,} with a target) x {df.shape[1] - 2:,} features")
    print(f"Written to {FEATURES_FILE.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
