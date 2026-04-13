import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def _augment(df: pd.DataFrame, n: int = 800, seed: int = 42) -> pd.DataFrame:
    """Synthetic data generation by perturbing real records."""
    from flood_risk import calculate_flood_risk
    rng = np.random.default_rng(seed)
    rows = []
    features = ["rainfall_mm_hr", "elevation_m", "drainage_capacity_mm_hr"]
    for _ in range(n):
        base = df.sample(1, random_state=int(rng.integers(0, 10000))).iloc[0]
        perturbed = {
            "rainfall_mm_hr":          max(0, base["rainfall_mm_hr"]          + rng.normal(0, 10)),
            "elevation_m":             max(0, base["elevation_m"]             + rng.normal(0, 5)),
            "drainage_capacity_mm_hr": max(1, base["drainage_capacity_mm_hr"] + rng.normal(0, 3)),
        }
        perturbed["flood_risk"] = calculate_flood_risk(
            perturbed["rainfall_mm_hr"],
            perturbed["elevation_m"],
            perturbed["drainage_capacity_mm_hr"],
        )
        rows.append(perturbed)
    return pd.DataFrame(rows)

def train_optimized_flood_model(data_path="ml_input_ready.csv", model_name="optimized_flood_model.pkl"):
    """
    Trains a Random Forest classifier to predict flood risk.
    Features: rainfall_mm_hr, elevation_m, drainage_capacity_mm_hr
    """
    # 1. Load Data
    if not os.path.exists(data_path):
        print(f"Warning: {data_path} not found. Falling back to flood_data.csv.")
        data_path = "flood_data.csv"
        if not os.path.exists(data_path):
            raise FileNotFoundError("No data found for training.")

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip().str.lower()

    # 2. Preprocessing
    features = ["rainfall_mm_hr", "elevation_m", "drainage_capacity_mm_hr"]
    target = "flood_risk"

    if target not in df.columns:
        from flood_risk import calculate_flood_risk
        df[target] = df.apply(lambda r: calculate_flood_risk(r[features[0]], r[features[1]], r[features[2]]), axis=1)

    # Augmentation
    print("Augmenting data...")
    augmented_df = _augment(df[features + [target]])
    full_df = pd.concat([df[features + [target]], augmented_df], ignore_index=True)

    X = full_df[features]
    y = full_df[target]

    # Encode Target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # 3. Training & Testing Split
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

    # 4. Model Training
    print(f"Training Random Forest on {len(X_train)} samples...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    # 5. Evaluation
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # 6. Save Model
    joblib.dump(model, model_name)
    joblib.dump(le, "optimized_encoder.pkl")
    print(f"\nModel saved as {model_name}")
    print(f"Encoder saved as optimized_encoder.pkl")

    return model, le

if __name__ == "__main__":
    train_optimized_flood_model()
