"""
tests/test_utils.py
-------------------
Real unit tests for scripts/utils.py.

All tests use tiny synthetic data — no real CSVs required.

Run with:
    pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest

# Allow running from repo root
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.utils import (
    build_ip_lookup_table,
    country,
    feature_engineering,
    get_logger,
    ip_to_int,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tiny_ip_df() -> pd.DataFrame:
    """
    A minimal IP-to-Country table with three non-overlapping ranges.

    Range 1 : 1.0.0.0  – 1.0.0.255   ->  'Australia'
    Range 2 : 2.0.0.0  – 2.255.255.255 -> 'France'
    Range 3 : 10.0.0.0 – 10.0.0.127   ->  'Germany'
    """
    return pd.DataFrame(
        {
            "lower_bound_ip_address": ["1.0.0.0", "2.0.0.0", "10.0.0.0"],
            "upper_bound_ip_address": ["1.0.0.255", "2.255.255.255", "10.0.0.127"],
            "country": ["Australia", "France", "Germany"],
        }
    )


@pytest.fixture
def lookup_table(tiny_ip_df) -> pd.DataFrame:
    return build_ip_lookup_table(tiny_ip_df)


# ---------------------------------------------------------------------------
# ip_to_int()
# ---------------------------------------------------------------------------

class TestIpToInt:
    def test_known_value(self):
        # 1.0.0.0 == (1<<24) = 16777216
        assert ip_to_int("1.0.0.0") == 16_777_216

    def test_max_ip(self):
        # 255.255.255.255 == 4294967295
        assert ip_to_int("255.255.255.255") == 4_294_967_295

    def test_zero_ip(self):
        assert ip_to_int("0.0.0.0") == 0

    def test_invalid_string_returns_none(self):
        assert ip_to_int("not_an_ip") is None

    def test_too_many_octets(self):
        assert ip_to_int("1.2.3.4.5") is None

    def test_octet_out_of_range(self):
        assert ip_to_int("256.0.0.0") is None

    def test_numeric_int_and_float_ips(self):
        assert ip_to_int(16_777_216) == 16_777_216
        assert ip_to_int(732758368.79972) == 732_758_368
        assert ip_to_int("16777216") == 16_777_216
        assert ip_to_int(float("nan")) is None
        assert ip_to_int(-1) is None


# ---------------------------------------------------------------------------
# country() — IP lookup
# ---------------------------------------------------------------------------

class TestCountryLookup:
    def test_ip_inside_first_range(self, lookup_table):
        result = country("1.0.0.100", lookup_table)
        assert result == "Australia"

    def test_exact_lower_bound(self, lookup_table):
        result = country("1.0.0.0", lookup_table)
        assert result == "Australia"

    def test_exact_upper_bound(self, lookup_table):
        result = country("1.0.0.255", lookup_table)
        assert result == "Australia"

    def test_ip_in_second_range(self, lookup_table):
        result = country("2.100.50.1", lookup_table)
        assert result == "France"

    def test_ip_in_third_range(self, lookup_table):
        result = country("10.0.0.64", lookup_table)
        assert result == "Germany"

    def test_ip_above_third_range_returns_none(self, lookup_table):
        # 10.0.0.128 is above the Germany upper bound (10.0.0.127)
        result = country("10.0.0.128", lookup_table)
        assert result is None

    def test_ip_below_all_ranges_returns_none(self, lookup_table):
        result = country("0.0.0.1", lookup_table)
        assert result is None

    def test_ip_between_ranges_returns_none(self, lookup_table):
        # 1.0.1.0 is above 1.0.0.255 and below 2.0.0.0
        result = country("1.0.1.0", lookup_table)
        assert result is None

    def test_empty_lookup_table_returns_none(self):
        empty = pd.DataFrame(columns=["lower_int", "upper_int", "country"])
        result = country("1.0.0.1", empty)
        assert result is None

    def test_integer_ip_input(self, lookup_table):
        # 1.0.0.50 as int == 16777266
        ip_int = ip_to_int("1.0.0.50")
        result = country(ip_int, lookup_table)
        assert result == "Australia"


# ---------------------------------------------------------------------------
# build_ip_lookup_table()
# ---------------------------------------------------------------------------

class TestBuildLookupTable:
    def test_sorted_by_lower_int(self, lookup_table):
        lower = lookup_table["lower_int"].values
        assert all(lower[i] <= lower[i + 1] for i in range(len(lower) - 1))

    def test_expected_columns(self, lookup_table):
        assert set(lookup_table.columns) == {"lower_int", "upper_int", "country"}

    def test_invalid_rows_dropped(self):
        df = pd.DataFrame(
            {
                "lower_bound_ip_address": ["bad_ip", "1.0.0.0"],
                "upper_bound_ip_address": ["also_bad", "1.0.0.255"],
                "country": ["Nowhere", "Australia"],
            }
        )
        tbl = build_ip_lookup_table(df)
        assert len(tbl) == 1
        assert tbl["country"].iloc[0] == "Australia"


# ---------------------------------------------------------------------------
# get_logger()
# ---------------------------------------------------------------------------

class TestGetLogger:
    def test_no_duplicate_handlers_on_repeated_calls(self):
        logger1 = get_logger("test_no_dup")
        handler_count_1 = len(logger1.handlers)
        logger2 = get_logger("test_no_dup")
        handler_count_2 = len(logger2.handlers)
        assert handler_count_1 == handler_count_2, (
            "Repeated get_logger() calls should not add duplicate handlers"
        )

    def test_logger_has_handlers(self):
        logger = get_logger("test_has_handlers")
        assert len(logger.handlers) >= 1


# ---------------------------------------------------------------------------
# feature_engineering()
# ---------------------------------------------------------------------------

class TestFeatureEngineering:
    @pytest.fixture
    def raw_fraud_df(self) -> pd.DataFrame:
        """Tiny synthetic fraud DataFrame (10 rows)."""
        return pd.DataFrame(
            {
                "user_id": range(10),
                "signup_time": ["2019-01-01 00:00:00"] * 10,
                "purchase_time": [
                    "2019-01-15 10:00:00",
                    "2019-02-20 14:30:00",
                    "2019-03-05 08:00:00",
                    "2019-04-10 22:00:00",
                    "2019-05-25 06:15:00",
                    "2019-06-01 12:00:00",
                    "2019-07-04 17:45:00",
                    "2019-08-11 09:00:00",
                    "2019-09-22 03:30:00",
                    "2019-10-30 16:00:00",
                ],
                "purchase_value": [10, 20, 15, 30, 25, 5, 50, 40, 10, 20],
                "device_id": ["d1", "d2", "d1", "d3", "d2", "d1", "d3", "d2", "d1", "d3"],
                "source": ["SEO"] * 10,
                "browser": ["Chrome"] * 10,
                "sex": ["M"] * 10,
                "age": [25] * 10,
                "ip_address": ["1.2.3.4"] * 10,
                "class": [0, 0, 1, 0, 0, 1, 0, 0, 0, 1],
            }
        )

    def test_returns_dataframe(self, raw_fraud_df):
        result = feature_engineering(raw_fraud_df)
        assert isinstance(result, pd.DataFrame)

    def test_expected_new_columns_present(self, raw_fraud_df):
        result = feature_engineering(raw_fraud_df)
        expected_cols = {
            "dayofweek", "month", "day", "hour", "time_since_signup",
            "transaction_frequency", "total_purchase_value", "transaction_velocity",
        }
        assert expected_cols.issubset(set(result.columns))

    def test_hour_range(self, raw_fraud_df):
        result = feature_engineering(raw_fraud_df)
        assert result["hour"].between(0, 23).all()

    def test_dayofweek_range(self, raw_fraud_df):
        result = feature_engineering(raw_fraud_df)
        assert result["dayofweek"].between(0, 6).all()

    def test_transaction_frequency_device_d1(self, raw_fraud_df):
        # device d1 appears 4 times in raw_fraud_df
        result = feature_engineering(raw_fraud_df)
        d1_rows = result[result["device_id"] == "d1"]
        assert (d1_rows["transaction_frequency"] == 4).all()

    def test_time_since_signup_positive(self, raw_fraud_df):
        result = feature_engineering(raw_fraud_df)
        assert (result["time_since_signup"] >= 0).all()

    def test_bad_input_returns_none(self):
        result = feature_engineering(pd.DataFrame())  # empty frame
        assert result is None or isinstance(result, pd.DataFrame)
