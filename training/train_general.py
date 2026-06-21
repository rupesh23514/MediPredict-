"""Train general symptom-based disease classifier."""

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from ml.config import GENERAL_ARTIFACTS, dataset_path, ensure_dirs
from ml.evaluation import compute_metrics, save_evaluation


def _load_general_data() -> pd.DataFrame:
    data = pd.read_csv(dataset_path("general"))
    data = data.drop(columns=["Unnamed: 133", "fluid_overload.1"], errors="ignore")
    if data["prognosis"].isna().all() and data["yellow_crust_ooze"].dtype == object:
        data["prognosis"] = data["yellow_crust_ooze"]
        data["yellow_crust_ooze"] = 0
    return data


def train():
    ensure_dirs()
    data = _load_general_data()

    features = data.drop("prognosis", axis=1)
    features = features.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    target = data["prognosis"]
    label_encoder = LabelEncoder()
    encoded_target = label_encoder.fit_transform(target)

    x_train, x_test, y_train, y_test = train_test_split(
        features, encoded_target, test_size=0.2, random_state=42, stratify=encoded_target
    )

    n_classes = len(np.unique(encoded_target))
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        tree_method="hist",
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)

    metrics = compute_metrics(y_test, predictions)
    save_evaluation(GENERAL_ARTIFACTS, y_test, predictions, labels=list(label_encoder.classes_))

    joblib.dump(model, GENERAL_ARTIFACTS / "model.joblib")
    joblib.dump(label_encoder, GENERAL_ARTIFACTS / "label_encoder.joblib")
    joblib.dump(metrics, GENERAL_ARTIFACTS / "summary_metrics.joblib")
    print(f"General model trained. Accuracy: {metrics['accuracy']:.4f}")
    return metrics


if __name__ == "__main__":
    train()
