import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

from churn_ews.modeling.split import time_split


FEATURES = [
    "tenure_days",
    "watch_minutes_28d",
    "sessions_28d",
    "distinct_genres_28d",
    "distinct_titles_28d",
    "billing_events_90d",
    "payment_failures_90d",
    "payment_fail_rate_90d",
    "avg_days_late_90d",
    "days_since_last_watch",
    "days_since_last_billing",
]

TARGET = "churn_30d"


def build_model():
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scaler", StandardScaler())]), FEATURES)
        ],
        remainder="drop",
    )

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",  # important with ~1.5% positives
        n_jobs=None,
    )

    return Pipeline([("pre", pre), ("clf", clf)])


def eval_split(name: str, model, X: pd.DataFrame, y: pd.Series):
    proba = model.predict_proba(X)[:, 1]
    roc = roc_auc_score(y, proba)
    ap = average_precision_score(y, proba)
    print(f"{name} ROC-AUC: {roc:.4f} | PR-AUC(AP): {ap:.4f}")


def main():
    df = pd.read_parquet("data/processed/training_table.parquet")

    train, val, test = time_split(df)

    model = build_model()

    X_tr, y_tr = train[FEATURES], train[TARGET]
    X_va, y_va = val[FEATURES], val[TARGET]
    X_te, y_te = test[FEATURES], test[TARGET]

    model.fit(X_tr, y_tr)

    eval_split("VAL", model, X_va, y_va)
    eval_split("TEST", model, X_te, y_te)


if __name__ == "__main__":
    main()

