import pandas as pd
from churn_ews.config import DATA_RAW_DIR

def load_subscriptions() -> pd.DataFrame:
    df = pd.read_parquet(DATA_RAW_DIR / "subscriptions.parquet")
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"] = pd.to_datetime(df["end_date"])
    return df

def load_usage() -> pd.DataFrame:
    df = pd.read_parquet(DATA_RAW_DIR / "usage_events.parquet")
    df["event_ts"] = pd.to_datetime(df["event_ts"])
    return df

def load_billing() -> pd.DataFrame:
    df = pd.read_parquet(DATA_RAW_DIR / "billing_events.parquet")
    df["event_ts"] = pd.to_datetime(df["event_ts"])
    return df

def load_content() -> pd.DataFrame:
    return pd.read_parquet(DATA_RAW_DIR / "content_catalog.parquet")
