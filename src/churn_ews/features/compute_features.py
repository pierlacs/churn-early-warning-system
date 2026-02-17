import pandas as pd

from churn_ews.config import USAGE_WINDOW_DAYS, BILLING_WINDOW_DAYS
from churn_ews.io.loaders import load_usage, load_billing, load_content, load_subscriptions


def _window(df: pd.DataFrame, t: pd.Timestamp, days: int) -> pd.DataFrame:
    start = t - pd.Timedelta(days=days)
    return df[(df["event_ts"] < t) & (df["event_ts"] >= start)]


def usage_features(snapshot_df: pd.DataFrame) -> pd.DataFrame:
    usage = load_usage()
    content = load_content()[["content_id", "genre"]]
    usage = usage.merge(content, on="content_id", how="left")

    out = []
    for t, g in snapshot_df.groupby("snapshot_date"):
        w = _window(usage, pd.Timestamp(t), USAGE_WINDOW_DAYS)
        w = w[w["user_id"].isin(g["user_id"])]

        agg = w.groupby("user_id").agg(
            watch_minutes_28d=("minutes_watched", "sum"),
            sessions_28d=("sessions", "sum"),
            last_watch_ts=("event_ts", "max"),
            distinct_genres_28d=("genre", "nunique"),
            distinct_titles_28d=("content_id", "nunique"),
        ).reset_index()

        agg["snapshot_date"] = pd.Timestamp(t)
        out.append(agg)

    feat = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return feat


def billing_features(snapshot_df: pd.DataFrame) -> pd.DataFrame:
    billing = load_billing()

    out = []
    for t, g in snapshot_df.groupby("snapshot_date"):
        w = _window(billing, pd.Timestamp(t), BILLING_WINDOW_DAYS)
        w = w[w["user_id"].isin(g["user_id"])]

        agg = w.groupby("user_id").agg(
            billing_events_90d=("event_type", "count"),
            payment_failures_90d=("event_type", lambda s: (s == "payment_failed").sum()),
            avg_days_late_90d=("days_late", "mean"),
            last_billing_ts=("event_ts", "max"),
        ).reset_index()

        # enforce numeric dtypes (Arrow backend can produce strings/objects)
        agg["billing_events_90d"] = pd.to_numeric(agg["billing_events_90d"], errors="coerce").fillna(0).astype("int64")
        agg["payment_failures_90d"] = pd.to_numeric(agg["payment_failures_90d"], errors="coerce").fillna(0).astype("int64")

        denom = agg["billing_events_90d"].clip(lower=1)
        agg["payment_fail_rate_90d"] = agg["payment_failures_90d"] / denom

        agg["snapshot_date"] = pd.Timestamp(t)
        out.append(agg)

    feat = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return feat


def tenure_feature(snapshot_df: pd.DataFrame) -> pd.DataFrame:
    subs = load_subscriptions()[["user_id", "start_date"]]
    merged = snapshot_df.merge(subs, on="user_id", how="left")
    merged["tenure_days"] = (merged["snapshot_date"] - merged["start_date"]).dt.days.clip(lower=0)
    return merged[["user_id", "snapshot_date", "tenure_days"]]


def finalize_features(snapshot_df: pd.DataFrame) -> pd.DataFrame:
    u = usage_features(snapshot_df)
    b = billing_features(snapshot_df)
    t = tenure_feature(snapshot_df)

    feat = snapshot_df[["user_id", "snapshot_date"]].copy()
    feat = feat.merge(t, on=["user_id", "snapshot_date"], how="left")
    feat = feat.merge(u, on=["user_id", "snapshot_date"], how="left")
    feat = feat.merge(b, on=["user_id", "snapshot_date"], how="left")

    # Derived recency
    feat["days_since_last_watch"] = (feat["snapshot_date"] - feat["last_watch_ts"]).dt.days
    feat["days_since_last_billing"] = (feat["snapshot_date"] - feat["last_billing_ts"]).dt.days

    # Fill missing (no events in window)
    fill_zero = [
        "watch_minutes_28d", "sessions_28d", "distinct_genres_28d", "distinct_titles_28d",
        "billing_events_90d", "payment_failures_90d", "payment_fail_rate_90d"
    ]
    for c in fill_zero:
        if c in feat.columns:
            feat[c] = feat[c].fillna(0)

    feat["avg_days_late_90d"] = feat["avg_days_late_90d"].fillna(0)
    feat["days_since_last_watch"] = feat["days_since_last_watch"].fillna(9999)
    feat["days_since_last_billing"] = feat["days_since_last_billing"].fillna(9999)

    return feat
