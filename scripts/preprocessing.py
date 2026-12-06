"""
scripts/preprocessing.py
------------------------
Leakage-free preprocessing and train/test splitting for raw fraud datasets.

Unlike the early EDA notebook (which scaled and aggregated across the full
dataset before splitting), this module:
  1. Computes row-level features (IP -> country, calendar parts, time_since_signup).
  2. Splits into train and test FIRST (stratified or chronological).
  3. Computes device-level velocity aggregations strictly on train_df and maps
     them onto test_df (unseen devices default to single-transaction stats).
  4. One-hot encodes categoricals on train_df and aligns test_df columns.
"""

from __future__ import annotations

import os
import sys
from typing import Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
from sklearn.model_selection import train_test_split

from scripts.utils import build_ip_lookup_table, map_ips_to_country


def load_raw_fraud_data(
    fraud_path: str = "data/Fraud_Data.csv",
    ip_path: str = "data/IpAddress_to_Country.csv",
) -> pd.DataFrame:
    """
    Load raw Fraud_Data.csv + IpAddress_to_Country.csv and extract row-level
    features only (no cross-row aggregations, no scaling).
    """
    for p in (fraud_path, ip_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Raw data file not found: {p}")

    df = pd.read_csv(fraud_path)
    ip_df = pd.read_csv(ip_path)

    # Fast O(n log n) IP-to-country mapping
    ip_lookup = build_ip_lookup_table(ip_df)
    df["country"] = map_ips_to_country(df["ip_address"], ip_lookup).fillna("Other")

    # Row-level temporal features (zero leakage)
    df["purchase_time"] = pd.to_datetime(df["purchase_time"])
    df["signup_time"] = pd.to_datetime(df["signup_time"])
    df["dayofweek"] = df["purchase_time"].dt.dayofweek
    df["month"] = df["purchase_time"].dt.month
    df["day"] = df["purchase_time"].dt.day
    df["hour"] = df["purchase_time"].dt.hour
    df["time_since_signup"] = (df["purchase_time"] - df["signup_time"]).dt.total_seconds()

    # Drop raw identifiers not used as features (keep device_id & purchase_time for split/agg)
    drop_cols = [c for c in ("user_id", "signup_time", "ip_address") if c in df.columns]
    return df.drop(columns=drop_cols)


def load_raw_credit_data(credit_path: str = "data/creditcard.csv") -> pd.DataFrame:
    """Load raw creditcard.csv and drop exact duplicate rows."""
    if not os.path.exists(credit_path):
        raise FileNotFoundError(f"Raw data file not found: {credit_path}")
    df = pd.read_csv(credit_path)
    return df.drop_duplicates().reset_index(drop=True)


def split_dataframe(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.3,
    split_strategy: str = "stratified",
    split_col: str | None = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame into train_df and test_df BEFORE any aggregations or scaling.
    """
    if split_strategy not in ("stratified", "time"):
        raise ValueError(f"Unknown split_strategy '{split_strategy}'. Choose 'stratified' or 'time'.")

    if split_strategy == "time":
        ordered = df.sort_values(split_col).reset_index(drop=True) if (split_col and split_col in df.columns) else df.reset_index(drop=True)
        split_idx = int(len(ordered) * (1.0 - test_size))
        return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_col],
    )
    return train_df.copy(), test_df.copy()


def add_device_velocity_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute device-level frequency, total spend, and velocity strictly on
    train_df and map them onto both train_df and test_df.

    Unseen device_ids in test_df default to:
      - transaction_frequency = 1
      - total_purchase_value  = row's own purchase_value
      - transaction_velocity  = row's own purchase_value
    """
    tr = train_df.copy()
    te = test_df.copy()

    if "device_id" not in tr.columns:
        return tr, te

    stats = (
        tr.groupby("device_id")["purchase_value"]
        .agg(transaction_frequency="size", total_purchase_value="sum")
        .reset_index()
    )
    stats["transaction_velocity"] = stats["total_purchase_value"] / stats["transaction_frequency"]

    tr = tr.merge(stats, on="device_id", how="left")
    te = te.merge(stats, on="device_id", how="left")

    # Fill unseen devices in test_df without touching test_df group statistics
    te["transaction_frequency"] = te["transaction_frequency"].fillna(1.0)
    te["total_purchase_value"] = te["total_purchase_value"].fillna(te["purchase_value"])
    te["transaction_velocity"] = te["transaction_velocity"].fillna(te["purchase_value"])

    return tr.drop(columns=["device_id"]), te.drop(columns=["device_id"])


def encode_and_align(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_cols: Tuple[str, ...] = ("sex", "browser", "source", "country"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    One-hot encode categorical columns on train_df and align test_df columns
    so unseen categories are ignored and missing categories are filled with 0.
    """
    present = [c for c in cat_cols if c in train_df.columns]
    if not present:
        return train_df, test_df

    tr_enc = pd.get_dummies(train_df, columns=present)
    te_enc = pd.get_dummies(test_df, columns=present)
    te_enc = te_enc.reindex(columns=tr_enc.columns, fill_value=0)
    return tr_enc, te_enc


def prepare_raw_train_test(
    dataset: str,
    split_strategy: str = "stratified",
    test_size: float | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    End-to-end leakage-free preparation from raw CSVs to (X_train, X_test, y_train, y_test).
    """
    if dataset == "fraud_data":
        df = load_raw_fraud_data()
        target_col = "class"
        ts = 0.3 if test_size is None else test_size
        tr_df, te_df = split_dataframe(
            df, target_col=target_col, test_size=ts,
            split_strategy=split_strategy, split_col="purchase_time",
        )
        tr_df, te_df = add_device_velocity_features(tr_df, te_df)
        for frame in (tr_df, te_df):
            if "purchase_time" in frame.columns:
                frame.drop(columns=["purchase_time"], inplace=True)
        tr_df, te_df = encode_and_align(tr_df, te_df)
    elif dataset == "creditdata":
        df = load_raw_credit_data()
        target_col = "Class"
        ts = 0.2 if test_size is None else test_size
        tr_df, te_df = split_dataframe(
            df, target_col=target_col, test_size=ts,
            split_strategy=split_strategy, split_col="Time",
        )
    else:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose 'fraud_data' or 'creditdata'.")

    X_train = tr_df.drop(columns=[target_col])
    y_train = tr_df[target_col]
    X_test = te_df.drop(columns=[target_col])
    y_test = te_df[target_col]
    return X_train, X_test, y_train, y_test
