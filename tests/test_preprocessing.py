"""
tests/test_preprocessing.py
---------------------------
Unit tests for leakage-free preprocessing in scripts/preprocessing.py.
Uses tiny synthetic DataFrames — no real CSVs required.
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.preprocessing import (
    add_device_velocity_features,
    encode_and_align,
    split_dataframe,
)


class TestSplitDataframe:
    def test_stratified_preserves_ratio(self):
        df = pd.DataFrame({
            "f1": range(100),
            "class": [1] * 10 + [0] * 90,
        })
        tr, te = split_dataframe(df, target_col="class", test_size=0.3, split_strategy="stratified")
        assert len(tr) == 70
        assert len(te) == 30
        assert te["class"].sum() == 3

    def test_time_split_is_chronological(self):
        df = pd.DataFrame({
            "purchase_time": pd.to_datetime(["2020-01-03", "2020-01-01", "2020-01-04", "2020-01-02"]),
            "class": [0, 1, 0, 1],
        })
        tr, te = split_dataframe(df, target_col="class", test_size=0.25, split_strategy="time", split_col="purchase_time")
        assert len(tr) == 3
        assert len(te) == 1
        assert te["purchase_time"].iloc[0] == pd.Timestamp("2020-01-04")


class TestDeviceVelocityNoLeakage:
    def test_unseen_device_in_test_defaults_to_single_tx(self):
        train_df = pd.DataFrame({
            "device_id": ["d1", "d1", "d2"],
            "purchase_value": [10.0, 30.0, 50.0],
        })
        test_df = pd.DataFrame({
            "device_id": ["d1", "d_unseen", "d_unseen"],
            "purchase_value": [20.0, 99.0, 101.0],
        })
        tr_out, te_out = add_device_velocity_features(train_df, test_df)

        assert "device_id" not in tr_out.columns
        assert "device_id" not in te_out.columns

        # Known device d1 in test gets train stats (freq=2, total=40, vel=20)
        assert te_out.loc[0, "transaction_frequency"] == 2
        assert te_out.loc[0, "transaction_velocity"] == 20.0

        # Unseen device d_unseen appears twice in test_df, MUST NOT aggregate test_df
        assert te_out.loc[1, "transaction_frequency"] == 1.0
        assert te_out.loc[1, "total_purchase_value"] == 99.0
        assert te_out.loc[1, "transaction_velocity"] == 99.0


class TestEncodeAndAlign:
    def test_unseen_test_category_ignored_and_missing_filled(self):
        train_df = pd.DataFrame({"country": ["US", "UK"], "x": [1, 2]})
        test_df = pd.DataFrame({"country": ["US", "Mars"], "x": [3, 4]})
        tr_enc, te_enc = encode_and_align(train_df, test_df, cat_cols=("country",))
        assert list(tr_enc.columns) == list(te_enc.columns)
        assert "country_Mars" not in te_enc.columns
        assert te_enc.loc[1, "country_US"] == 0
        assert te_enc.loc[1, "country_UK"] == 0
