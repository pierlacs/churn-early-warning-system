import pandas as pd


def time_split(
    df: pd.DataFrame,
    date_col: str = "snapshot_date",
    train_end: str = "2023-06-30",
    val_end: str = "2024-03-31",
):
    """
    Time-based split:
    - train: <= train_end
    - val:   (train_end, val_end]
    - test:  > val_end
    """
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col])

    train = d[d[date_col] <= pd.Timestamp(train_end)].copy()
    val = d[(d[date_col] > pd.Timestamp(train_end)) & (d[date_col] <= pd.Timestamp(val_end))].copy()
    test = d[d[date_col] > pd.Timestamp(val_end)].copy()

    return train, val, test
