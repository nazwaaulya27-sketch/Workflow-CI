import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os

# ─── 1. Load Dataset ───────────────────────────────────────────────────────────
df = pd.read_csv("indonesian_food_recipes_preprocessing.csv")
print(f"Dataset loaded: {df.shape}")

# ─── 2. Persiapan Fitur & Target ──────────────────────────────────────────────
# Ambil kolom encoded sebagai fitur
feature_cols = [c for c in df.columns if c.endswith("_encoded")]

# Jika tidak ada kolom _encoded, encode semua kolom object
if not feature_cols:
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col + "_encoded"] = le.fit_transform(df[col].astype(str))
    feature_cols = [c for c in df.columns if c.endswith("_encoded")]

# Target: kolom encoded pertama (biasanya kategori/jenis masakan)
target_col = feature_cols[0]
feature_cols = feature_cols[1:]  # sisanya jadi fitur

if not feature_cols:
    # fallback: pakai semua numerik kecuali target
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    feature_cols = [c for c in num_cols if c != target_col]

X = df[feature_cols]
y = df[target_col]

print(f"Fitur   : {feature_cols}")
print(f"Target  : {target_col} ({y.nunique()} kelas)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train   : {X_train.shape}, Test: {X_test.shape}")

# ─── 3. MLflow Experiment ──────────────────────────────────────────────────────
mlflow.set_experiment("Indonesian_Food_Recipes")

params = {
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42,
}

with mlflow.start_run(run_name="RandomForest_Baseline"):

    # Log parameter
    mlflow.log_params(params)

    # Train model
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    # Evaluasi
    y_pred = model.predict(X_test)
    acc       = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall    = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1        = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    # Log metrik
    mlflow.log_metric("accuracy",  acc)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall",    recall)
    mlflow.log_metric("f1_score",  f1)

    # Log model sebagai artefak
    mlflow.sklearn.log_model(model, "model")

    # Log dataset info sebagai artefak tambahan
    with open("dataset_info.txt", "w") as f:
        f.write(f"Dataset shape : {df.shape}\n")
        f.write(f"Features      : {feature_cols}\n")
        f.write(f"Target        : {target_col}\n")
        f.write(f"Train size    : {X_train.shape[0]}\n")
        f.write(f"Test size     : {X_test.shape[0]}\n")
    mlflow.log_artifact("dataset_info.txt")

    run_id = mlflow.active_run().info.run_id

    print("\n========== HASIL ==========")
    print(f"Run ID    : {run_id}")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print("============================")
    print(f"\nBuka http://127.0.0.1:5000 untuk lihat hasil di MLflow UI")
    print(f"Run ID untuk serving: {run_id}")

# Simpan run_id ke file biar mudah dipakai di Kriteria 4
with open("run_id.txt", "w") as f:
    f.write(run_id)
print(f"\nRun ID disimpan di run_id.txt")