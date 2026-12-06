"""
scripts/utils.py
----------------
Shared utilities for the fraud-detection project:
  - Logging setup (call get_logger() — never creates duplicate handlers)
  - plot_data()       : histogram or bar chart for a single column
  - bivariant_plot()  : grouped bar chart vs target column
  - country()         : fast IP → country lookup using searchsorted
  - ip_to_int()       : convert dotted-decimal IP string to int
  - geographical_plot(): choropleth of fraud by country (requires geopandas)
  - feature_engineering(): derive time / velocity features from fraud_df
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import matplotlib.colors as cl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Logging — handlers are added only once, even on repeated imports
# ---------------------------------------------------------------------------

def get_logger(name: str = "fraud_detection") -> logging.Logger:
    """
    Return a module-level logger with INFO and ERROR file handlers.

    Calling this function multiple times with the same *name* returns the same
    logger object without adding duplicate handlers.

    The ``logs/`` directory is created on first call if it does not exist.
    """
    logger = logging.getLogger(name)

    # Only configure if no handlers have been attached yet
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)

        log_dir = os.path.join(os.getcwd(), "logs")
        os.makedirs(log_dir, exist_ok=True)   # safe even if dir already exists

        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s :: %(message)s",
            datefmt="%Y-%m-%d %H:%M",
        )

        info_handler = logging.FileHandler(os.path.join(log_dir, "Info.log"))
        info_handler.setLevel(logging.INFO)
        info_handler.setFormatter(formatter)
        logger.addHandler(info_handler)

        error_handler = logging.FileHandler(os.path.join(log_dir, "Error.log"))
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(formatter)
        logger.addHandler(error_handler)

    return logger


# Module-level logger — other scripts import this directly
logger = get_logger()


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_data(data: pd.DataFrame, column: str) -> None:
    """
    Plot a histogram for numeric columns and a bar chart for categorical ones.

    The original code checked only the first row's value via isinstance(), which
    is fragile (e.g. a numeric column whose first value is NaN, or a column
    stored as object dtype containing ints).  This version uses the pandas
    dtype instead.

    Parameters
    ----------
    data   : DataFrame containing the column
    column : column name to plot
    """
    try:
        dtype = data[column].dtype

        if pd.api.types.is_numeric_dtype(dtype):
            logger.info("Plotting histogram for '%s' column", column)
            plt.figure()
            plt.hist(data[column].dropna(), bins=100, color="steelblue", edgecolor="black")
            plt.xlabel(column)
            plt.ylabel("Frequency")
            plt.title(f"Histogram — {column}")
            plt.tight_layout()
            plt.show()
        else:
            logger.info("Plotting bar chart for '%s' column", column)
            counts = data[column].value_counts()
            counts.plot(kind="bar", color="steelblue", edgecolor="black", linewidth=1.5)
            plt.xlabel(column)
            plt.ylabel("Frequency")
            plt.title(f"Distribution of {column}")
            plt.tight_layout()
            plt.show()

    except Exception as exc:
        logger.error("plot_data failed for column '%s': %s", column, exc)
        print(f"Error plotting '{column}': {exc}")


def bivariant_plot(data: pd.DataFrame, columns: list[str]) -> None:
    """
    Grouped bar charts of each column in *columns*, split by 'class'.

    Parameters
    ----------
    data    : DataFrame with a 'class' target column
    columns : list of categorical column names to plot
    """
    try:
        logger.info("Starting grouped bar charts for columns: %s", columns)
        fig, ax = plt.subplots(nrows=1, ncols=len(columns), figsize=(18, 8))
        # Ensure ax is always iterable even when len(columns) == 1
        if len(columns) == 1:
            ax = [ax]
        for i, col in enumerate(columns):
            sns.countplot(x=col, data=data, hue="class", palette="deep", ax=ax[i])
            ax[i].set_title(f"Bar chart — {col}")
        plt.tight_layout()
        plt.show()
    except Exception as exc:
        logger.error("bivariant_plot failed: %s", exc)


# ---------------------------------------------------------------------------
# IP → country lookup (fast version)
# ---------------------------------------------------------------------------

def ip_to_int(ip: str | int | float) -> Optional[int]:
    """
    Convert an IPv4 address (dotted-decimal string OR numeric int/float)
    to a 32-bit integer in [0, 4294967295].

    Supports both:
      - Dotted-decimal strings: ``"1.0.0.0"`` -> ``16777216``
      - Numeric IPs (as stored in Fraud_Data.csv / IpAddress_to_Country.csv):
        ``16777216`` or ``732758368.79972`` -> ``16777216`` / ``732758368``

    Returns None if the value is missing, NaN, or out of valid IPv4 range.
    """
    if ip is None:
        return None
    if isinstance(ip, (int, np.integer)):
        val = int(ip)
        return val if 0 <= val <= 4_294_967_295 else None
    if isinstance(ip, (float, np.floating)):
        if np.isnan(ip):
            return None
        val = int(ip)
        return val if 0 <= val <= 4_294_967_295 else None

    s = str(ip).strip()
    if not s or s.lower() == "nan":
        return None

    # Dotted-decimal IPv4 string
    if "." in s:
        parts = s.split(".")
        if len(parts) == 4:
            try:
                octets = [int(p) for p in parts]
                if all(0 <= o <= 255 for o in octets):
                    return (octets[0] << 24) | (octets[1] << 16) | (octets[2] << 8) | octets[3]
            except ValueError:
                return None
            return None

    # Numeric string (e.g. "16777216" or "732758368.79972")
    try:
        val_f = float(s)
        if np.isnan(val_f):
            return None
        val = int(val_f)
        return val if 0 <= val <= 4_294_967_295 else None
    except ValueError:
        return None


def build_ip_lookup_table(ip_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pre-process the IP-to-country table so lookups are O(log n) instead of O(n).
    Vectorized fast-path when bounds are already numeric; falls back to ip_to_int()
    for dotted-decimal strings.
    """
    df = ip_df.copy()
    if pd.api.types.is_numeric_dtype(df["lower_bound_ip_address"]) and pd.api.types.is_numeric_dtype(df["upper_bound_ip_address"]):
        df["lower_int"] = df["lower_bound_ip_address"]
        df["upper_int"] = df["upper_bound_ip_address"]
    else:
        df["lower_int"] = df["lower_bound_ip_address"].apply(ip_to_int)
        df["upper_int"] = df["upper_bound_ip_address"].apply(ip_to_int)
    df = df.dropna(subset=["lower_int", "upper_int"])
    df["lower_int"] = df["lower_int"].astype(np.int64)
    df["upper_int"] = df["upper_int"].astype(np.int64)
    df = df.sort_values("lower_int").reset_index(drop=True)
    return df[["lower_int", "upper_int", "country"]]


_RAW_IP_CACHE: dict[tuple[int, int], pd.DataFrame] = {}


def country(x, ip_lookup: pd.DataFrame) -> Optional[str]:
    """
    Look up the country for a single IP address value *x*.

    *x* may be a dotted-decimal string (e.g. '192.168.1.1') or a pre-converted
    integer.  *ip_lookup* must be the output of ``build_ip_lookup_table()``.

    Complexity: O(log n) per call (binary search), vs O(n) for the original
    full-scan implementation.

    Parameters
    ----------
    x         : IP address as string or int
    ip_lookup : sorted lookup table from build_ip_lookup_table()

    Returns
    -------
    country name string, or None if not found
    """
    try:
        ip_int = ip_to_int(x)
        if ip_int is None:
            return None

        # Backward compatibility: if caller passed raw ip_df instead of build_ip_lookup_table(ip_df),
        # cache the built lookup table so .apply() does not rebuild it 151k times.
        if "lower_int" not in ip_lookup.columns and "lower_bound_ip_address" in ip_lookup.columns:
            cache_key = (id(ip_lookup), len(ip_lookup))
            if cache_key not in _RAW_IP_CACHE:
                _RAW_IP_CACHE.clear()
                _RAW_IP_CACHE[cache_key] = build_ip_lookup_table(ip_lookup)
            ip_lookup = _RAW_IP_CACHE[cache_key]

        if ip_lookup.empty:
            return None

        lower_arr = ip_lookup["lower_int"].values
        # Find the last range whose lower bound <= ip_int
        idx = np.searchsorted(lower_arr, ip_int, side="right") - 1
        if idx < 0:
            return None
        if ip_int <= ip_lookup["upper_int"].values[idx]:
            return ip_lookup["country"].values[idx]
        return None
    except Exception as exc:
        logger.error("country() lookup failed for IP %s: %s", x, exc)
        return None


def map_ips_to_country(ips: pd.Series, ip_lookup: pd.DataFrame) -> pd.Series:
    """
    Vectorized O(n_fraud * log(n_ip)) IP-to-country mapping for a full Series.

    Uses ``np.searchsorted`` in C across all IPs at once instead of row-by-row
    ``.apply()``.  Maps 151k rows against 138k IP ranges in < 0.2 seconds.
    """
    if ip_lookup.empty:
        return pd.Series([None] * len(ips), index=ips.index, dtype=object)

    ip_ints = ips.map(ip_to_int)
    valid_mask = ip_ints.notna().values
    result = np.empty(len(ips), dtype=object)
    result[:] = None

    if valid_mask.any():
        valid_vals = ip_ints.values[valid_mask].astype(np.int64)
        lower_arr = ip_lookup["lower_int"].values
        upper_arr = ip_lookup["upper_int"].values
        countries = ip_lookup["country"].values

        idx = np.searchsorted(lower_arr, valid_vals, side="right") - 1
        in_bounds = (idx >= 0) & (valid_vals <= upper_arr[np.maximum(idx, 0)])
        matched = np.where(in_bounds, countries[np.maximum(idx, 0)], None)
        result[valid_mask] = matched

    return pd.Series(result, index=ips.index, dtype=object)


# ---------------------------------------------------------------------------
# Geographical plot (requires geopandas — optional dependency)
# ---------------------------------------------------------------------------

_COUNTRY_NAME_ALIASES = {
    "United States": "United States of America",
    "Russian Federation": "Russia",
    "Korea Republic of": "South Korea",
    "Korea, Republic of": "South Korea",
    "Viet Nam": "Vietnam",
    "Iran (Islamic Republic of)": "Iran",
    "Taiwan; Republic of China (TW)": "Taiwan",
    "Tanzania United Republic of": "United Republic of Tanzania",
    "Czech Republic": "Czechia",
    "Syrian Arab Republic": "Syria",
    "Venezuela": "Venezuela",
    "Moldova Republic of": "Moldova",
}


def geographical_plot(fraud_df: pd.DataFrame, world_gdf) -> None:
    """
    Draw a choropleth showing fraud count by country.

    Parameters
    ----------
    fraud_df  : fraud DataFrame with 'country' and 'class' columns
    world_gdf : GeoDataFrame of world boundaries (e.g. Natural Earth shapefile
                or naturalearth_lowres).  Supports 'ADMIN', 'NAME', 'name',
                or 'COUNTRY' column for country names.
    """
    try:
        # Auto-detect the country name column in world_gdf
        name_col = next(
            (c for c in ("ADMIN", "NAME", "name", "COUNTRY", "country") if c in world_gdf.columns),
            None,
        )
        if name_col is None:
            raise KeyError(
                f"world_gdf must contain a country name column (e.g. 'ADMIN' or 'name'). "
                f"Found: {list(world_gdf.columns)}"
            )

        df = fraud_df.copy()
        df["country"] = df["country"].replace(_COUNTRY_NAME_ALIASES)

        fraud_by_country = (
            df[(df["class"] == 1) & (df["country"].notna()) & (df["country"] != "Other")]
            .groupby("country")
            .size()
            .reset_index(name="count")
        )

        world_plot = world_gdf.merge(
            fraud_by_country, left_on=name_col, right_on="country", how="left"
        )

        matched = int(world_plot["count"].notna().sum())
        if matched == 0:
            msg = (
                "geographical_plot: 0 countries matched between fraud_df['country'] "
                f"and world_gdf['{name_col}']. Check that country() / map_ips_to_country() "
                "was run with build_ip_lookup_table(ip_df)."
            )
            logger.warning(msg)
            print(f"WARNING: {msg}")
            return

        vmax = max(1, int(world_plot["count"].max()))
        norm = cl.SymLogNorm(linthresh=50, linscale=1.0, vmin=1, vmax=vmax)
        logger.info("Plotting geographical fraud heatmap (%d matched countries, max=%d)", matched, vmax)

        fig, ax = plt.subplots(1, 1, figsize=(15, 10))
        world_plot.boundary.plot(ax=ax, linewidth=0.8, color="#444444")
        world_plot.plot(
            column="count",
            ax=ax,
            legend=True,
            legend_kwds={"label": "Fraud Count by Country", "orientation": "horizontal"},
            cmap="Greens",
            norm=norm,
            missing_kwds={"color": "#f0f0f0", "label": "No recorded fraud"},
        )
        plt.title("Fraud Count Heatmap by Country")
        plt.tight_layout()
        plt.show()
    except Exception as exc:
        logger.error("geographical_plot failed: %s", exc)
        print(f"geographical_plot error: {exc}")


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def feature_engineering(fraud_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Derive features from the raw fraud DataFrame.

    Features added
    --------------
    - transaction_frequency  : number of transactions per device_id
    - total_purchase_value   : sum of purchase_value per device_id
    - transaction_velocity   : total_purchase_value / transaction_frequency
    - dayofweek, month, day, hour : extracted from purchase_time
    - time_since_signup      : seconds between signup_time and purchase_time

    Important: all aggregations are computed on the FULL dataset before the
    train/test split.  This is acceptable for device-level frequency features
    because device_id is not a future-looking feature; however, in a strict
    time-based split setting you should recompute these on the training window
    only.  See the README for details.

    Parameters
    ----------
    fraud_df : raw Fraud_Data DataFrame

    Returns
    -------
    DataFrame with new feature columns, or None on error
    """
    try:
        logger.info("Generating features from raw fraud DataFrame")
        df = fraud_df.copy()

        df["purchase_time"] = pd.to_datetime(df["purchase_time"])
        df["signup_time"] = pd.to_datetime(df["signup_time"])

        # Time-based features (no leakage — derived from the row itself)
        df["dayofweek"] = df["purchase_time"].dt.dayofweek
        df["month"] = df["purchase_time"].dt.month
        df["day"] = df["purchase_time"].dt.day
        df["hour"] = df["purchase_time"].dt.hour
        df["time_since_signup"] = (
            df["purchase_time"] - df["signup_time"]
        ).dt.total_seconds()

        # Device-level aggregation features
        # NOTE: computed on full data — see docstring for caveat
        tx_freq = (
            df.groupby("device_id")
            .size()
            .reset_index(name="transaction_frequency")
        )
        total_pv = (
            df.groupby("device_id")["purchase_value"]
            .sum()
            .reset_index(name="total_purchase_value")
        )
        user_metrics = tx_freq.merge(total_pv, on="device_id", how="inner")
        user_metrics["transaction_velocity"] = (
            user_metrics["total_purchase_value"] / user_metrics["transaction_frequency"]
        )

        df = df.merge(user_metrics, on="device_id", how="inner")
        return df

    except Exception as exc:
        logger.error("feature_engineering failed: %s", exc)
        return None
