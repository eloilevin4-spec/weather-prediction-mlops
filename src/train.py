"""Entraînement + suivi MLflow (Étape 2)."""
import yaml
import pandas as pd
import joblib
from pathlib import Path
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROCESSED_PATH = Path("data/processed/weather_clean.csv")
MODEL_PATH = Path("models/model.pkl")
PARAMS_PATH = Path("params.yaml")

def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, preds),
        "RMSE": mean_squared_error(y_test, preds) ** 0.5,
        "R2": r2_score(y_test, preds),
    }

def main():
    with open(PARAMS_PATH) as f:
        params = yaml.safe_load(f)
    df = pd.read_csv(PROCESSED_PATH)
    features = params["features"]
    target = params["train"]["target"]
    X, y = df[features], df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=params["train"]["test_size"],
        random_state=params["train"]["random_state"], shuffle=False
    )

    mlflow.set_experiment("weather_prediction")
    candidates = {
        "RandomForest": RandomForestRegressor(
            n_estimators=params["models"]["random_forest"]["n_estimators"],
            max_depth=params["models"]["random_forest"]["max_depth"],
            random_state=params["train"]["random_state"],
        ),
        "DecisionTree": DecisionTreeRegressor(
            max_depth=params["models"]["decision_tree"]["max_depth"],
            random_state=params["train"]["random_state"],
        ),
    }
    best_model, best_rmse, best_name = None, float("inf"), ""
    for name, model in candidates.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)
            mlflow.log_params(model.get_params())
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                 model,
                name=name,
                skops_trusted_types=["sklearn.tree._tree.Tree"]
)
            print(f"🔧 {name}: MAE={metrics['MAE']:.3f} RMSE={metrics['RMSE']:.3f} R2={metrics['R2']:.3f}")
            if metrics["RMSE"] < best_rmse:
                best_rmse, best_model, best_name = metrics["RMSE"], model, name

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": features, "name": best_name}, MODEL_PATH)
    print(f"🏆 Meilleur: {best_name} -> {MODEL_PATH}")

if __name__ == "__main__":
    main()