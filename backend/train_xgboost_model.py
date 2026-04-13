import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb

def _augment_data(df, n=1000, seed=42):
    """Synthetic data generation for flood risk."""
    from flood_risk import calculate_flood_risk
    rng = np.random.default_rng(seed)
    rows = []
    features = ["rainfall_mm_hr", "elevation_m", "drainage_capacity_mm_hr"]
    for _ in range(n):
        base = df.sample(1, random_state=int(rng.integers(0, 10000))).iloc[0]
        perturbed = {
            "rainfall_mm_hr":          max(0, base["rainfall_mm_hr"]          + rng.normal(0, 12)),
            "elevation_m":             max(0, base["elevation_m"]             + rng.normal(0, 8)),
            "drainage_capacity_mm_hr": max(1, base["drainage_capacity_mm_hr"] + rng.normal(0, 5)),
        }
        perturbed["flood_risk"] = calculate_flood_risk(
            perturbed["rainfall_mm_hr"],
            perturbed["elevation_m"],
            perturbed["drainage_capacity_mm_hr"],
        )
        rows.append(perturbed)
    return pd.DataFrame(rows)

def train_xgboost_flood_model(data_path="flood_data.csv", model_name="xgboost_flood_model.pkl"):
    """
    Trains an XGBoost classifier for flood risk.
    """
    # 1. Load & Augment Data
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip().str.lower()
    
    features = ["rainfall_mm_hr", "elevation_m", "drainage_capacity_mm_hr"]
    target = "flood_risk"

    from flood_risk import calculate_flood_risk
    df[target] = df.apply(lambda r: calculate_flood_risk(r[features[0]], r[features[1]], r[features[2]]), axis=1)

    print(f"Augmenting data from {len(df)} base samples to ~1000...")
    augmented_df = _augment_data(df[features + [target]], n=1000)
    full_df = pd.concat([df[features + [target]], augmented_df], ignore_index=True)

    # 2. Preprocessing
    X = full_df[features]
    y = full_df[target]
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

    # 3. XGBoost Hyperparameters & Training
    print("Training XGBoost Classifier...")
    model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        objective='multi:softprob',
        num_class=len(le.classes_),
        random_state=42,
        eval_metric='mlogloss'
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # 4. Evaluation
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*40)
    print(f" XGBoost Model Evaluation ")
    print("="*40)
    print(f"Accuracy: {accuracy:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # 5. Save Artifacts
    joblib.dump(model, model_name)
    joblib.dump(le, "xgboost_encoder.pkl")
    print(f"\nModel saved: {model_name}")
    print(f"Encoder saved: xgboost_encoder.pkl")

    return model, le

if __name__ == "__main__":
    train_xgboost_flood_model()
