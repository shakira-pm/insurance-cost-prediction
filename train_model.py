
from pathlib import Path
import json
import joblib
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "insurance.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("MEMULAI PROSES PELATIHAN MODEL")

if not DATA_PATH.exists():
    raise FileNotFoundError("File data/insurance.csv tidak ditemukan.")

df = pd.read_csv(DATA_PATH)

print("\nINFORMASI DATASET")
print("Jumlah baris:", df.shape[0])
print("Jumlah kolom:", df.shape[1])
print("Nama kolom:", df.columns.tolist())
print("\nJumlah data kosong:")
print(df.isnull().sum())

required_columns = [
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region",
    "charges"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Kolom tidak ditemukan: {missing_columns}")

if df[required_columns].isnull().any().any():
    raise ValueError("Dataset memiliki data kosong. Periksa dataset terlebih dahulu.")

df = df[required_columns].copy()

X = df.drop(columns=["charges"])
y = df["charges"]

numeric_features = [
    "age",
    "bmi",
    "children"
]

categorical_features = [
    "sex",
    "smoker",
    "region"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            "passthrough",
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nJUMLAH DATA LATIH:", len(X_train))
print("JUMLAH DATA UJI:", len(X_test))

print("\nMELATIH MODEL...")

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

feature_names = (
    pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)

feature_importances = (
    pipeline.named_steps["model"]
    .feature_importances_
)

importance_data = sorted(
    [
        {
            "feature": str(name),
            "importance": float(importance)
        }
        for name, importance in zip(
            feature_names,
            feature_importances
        )
    ],
    key=lambda item: item["importance"],
    reverse=True
)

metrics = {
    "algorithm": "Random Forest Regressor",
    "dataset": "Medical Cost Personal Dataset",
    "total_data": int(len(df)),
    "training_data": int(len(X_train)),
    "testing_data": int(len(X_test)),
    "features": required_columns[:-1],
    "target": "charges",
    "MAE": float(mae),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "R2": float(r2),
    "feature_importances": importance_data,
    "python_library_versions": {
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__
    }
}

joblib.dump(
    pipeline,
    MODEL_DIR / "insurance_model.joblib",
    compress=3
)

with open(
    MODEL_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

print("\nHASIL EVALUASI MODEL")
print("MAE :", round(mae, 2))
print("MSE :", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2  :", round(r2, 4))

print("\nMODEL BERHASIL DISIMPAN")
print("Lokasi:", MODEL_DIR / "insurance_model.joblib")
print("Informasi evaluasi:", MODEL_DIR / "metrics.json")

print("\nPROSES PELATIHAN SELESAI")