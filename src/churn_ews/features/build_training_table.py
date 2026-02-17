import pandas as pd

from churn_ews.config import DATA_INTERIM_DIR, DATA_PROCESSED_DIR
from churn_ews.features.compute_features import finalize_features


def build_training_table() -> pd.DataFrame:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    labels = pd.read_parquet(DATA_INTERIM_DIR / "snapshot_labels.parquet")
    labels["snapshot_date"] = pd.to_datetime(labels["snapshot_date"])

    # build features for the same (user_id, snapshot_date) panel
    feat = finalize_features(labels)

    train = labels.merge(
        feat,
        on=["user_id", "snapshot_date"],
        how="left",
        validate="one_to_one",
    )

    out_path = DATA_PROCESSED_DIR / "training_table.parquet"
    train.to_parquet(out_path, index=False)

    print("Training table saved:", out_path)
    print("Shape:", train.shape)
    print("Columns:", list(train.columns))

    return train


if __name__ == "__main__":
    build_training_table()
