import pandas as pd

from churn_ews.features.snapshot import (
    load_subscriptions,
    make_snapshot_dates,
    get_active_users_at,
    label_churn_30d,
)

from churn_ews.config import (
    SIMULATION_START,
    SIMULATION_END,
    DATA_INTERIM_DIR,
)


def build_snapshot_label_table():
    DATA_INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    subs = load_subscriptions()

    snapshot_dates = make_snapshot_dates(
        SIMULATION_START,
        SIMULATION_END,
    )

    all_snapshots = []

    for t in snapshot_dates:
        active = get_active_users_at(subs, t)
        labeled = label_churn_30d(active, t)
        all_snapshots.append(labeled)

    snapshot_table = pd.concat(all_snapshots, ignore_index=True)

    snapshot_table.to_parquet(
        DATA_INTERIM_DIR / "snapshot_labels.parquet",
        index=False,
    )

    print("Snapshot label table created.")
    print("Shape:", snapshot_table.shape)

    return snapshot_table


if __name__ == "__main__":
    build_snapshot_label_table()
