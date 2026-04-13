import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

def _augment_data(df, n=1200, seed=42):
    """Synthetic data generation with noise and rule-based labeling."""
    from flood_risk import calculate_flood_risk
    rng = np.random.default_rng(seed)
    rows = []
    features = ["rainfall_mm_hr", "elevation_m", "drainage_capacity_mm_hr"]
    for _ in range(n):
        base = df.sample(1, random_state=int(rng.integers(0, 10000))).iloc[0]
        # Perturb features
        perturbed = {
            "rainfall_mm_hr":          max(0, base["rainfall_mm_hr"]          + rng.normal(0, 15)), # More noise
            "elevation_m":             max(0, base["elevation_m"]             + rng.normal(0, 10)),
            "drainage_capacity_mm_hr": max(1, base["drainage_capacity_mm_hr"] + rng.normal(0, 5)),
        }
        # Re-calculate target based on rule-set
        perturbed["flood_risk"] = calculate_flood_risk(
            perturbed["rainfall_mm_hr"],
            perturbed["elevation_m"],
            perturbed["drainage_capacity_mm_hr"],
        )
        rows.append(perturbed)
    return pd.DataFrame(rows)

def train_high_perf_model(data_path="flood_data.csv", model_name="high_perf_flood_model.pkl"):
    """
    Trains a high-performance Random Forest classifier.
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

    print(f"Augmenting data to 1200+ samples for better generalization...")
    augmented_df = _augment_data(df[features + [target]], n=1200)
    full_df = pd.concat([df[features + [target]], augmented_df], ignore_index=True)

    # 2. Preprocessing
    X = full_df[features]
    y = full_df[target]
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

    # 3. Model Training (High-perf RF)
    print("Training High-Performance Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=300,        # More trees
        max_depth=12,           # Deeper trees
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced', # Handle class imbalance
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # 4. Evaluation
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print("\n" + "="*45)
    print(f" High-Performance Model Evaluation ")
    print("="*45)
    print(f"Overall Accuracy: {accuracy:.2%}")
    print(f"Weighted F1-Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # 5. Save Artifacts
    joblib.dump(model, model_name)
    joblib.dump(le, "high_perf_encoder.pkl")
    print(f"\nModel saved: {model_name}")
    print(f"Encoder saved: high_perf_encoder.pkl")

    return model, le

if __name__ == "__main__":
    train_high_perf_model()
