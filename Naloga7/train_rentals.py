import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PowerTransformer, StandardScaler

from serving.rentals import (
    CATEGORY_COLUMNS,
    DEW_POINT,
    IMPUTE_COLUMNS,
    POWER_COLUMNS,
    apply_advanced_weather,
    build_features,
    encode_categories,
    prepare_rentals,
)

HERE = Path(__file__).resolve().parent
SEED = 1234


def fit_rentals(raw: pd.DataFrame, target: pd.Series, advanced: bool) -> dict:
    features = build_features(raw, advanced)
    categories = {column: sorted(features[column].unique()) for column in CATEGORY_COLUMNS}
    artifact = {"advanced": advanced, "categories": categories}

    if advanced:
        known = features[DEW_POINT].notna()
        imputer = LinearRegression().fit(
            features.loc[known, IMPUTE_COLUMNS], features.loc[known, DEW_POINT]
        )
        power = PowerTransformer(method="yeo-johnson").fit(features[POWER_COLUMNS])
        artifact.update(imputer=imputer, power=power)
        features = apply_advanced_weather(features, imputer, power)
    else:
        artifact["dew_point_mean"] = features[DEW_POINT].mean()
        features[DEW_POINT] = features[DEW_POINT].fillna(artifact["dew_point_mean"])

    encoded = encode_categories(features, categories)
    artifact["encoded_columns"] = encoded.columns.tolist()
    if advanced:
        scaler = StandardScaler().fit(encoded)
        scaled = scaler.transform(encoded)
        scores = mutual_info_regression(scaled, target, random_state=SEED)
        artifact["scaler"] = scaler
        artifact["selected_columns"] = encoded.columns[np.argsort(scores)[-14:]].tolist()
        model = MLPRegressor(random_state=SEED)
    else:
        artifact["selected_columns"] = list(encoded.columns)
        model = LinearRegression()

    artifact["model"] = model.fit(prepare_rentals(raw, artifact), target)
    return artifact


def main():
    raw = pd.read_csv(HERE.parent / "Naloga3" / "bike_data.csv")
    target = raw.pop("rented_bike_count")
    x_train, x_test, y_train, y_test = train_test_split(
        raw, target, test_size=0.3, random_state=SEED
    )
    destination = HERE / "models"
    destination.mkdir(exist_ok=True)
    for name in ("mlp", "linear"):
        artifact = fit_rentals(x_train, y_train, advanced=name == "mlp")
        prediction = artifact["model"].predict(prepare_rentals(x_test, artifact))
        joblib.dump(artifact, destination / f"rentals_{name}.joblib", compress=3)
        print(json.dumps({name: {
            "test_size": len(y_test),
            "mae": mean_absolute_error(y_test, prediction),
            "mse": mean_squared_error(y_test, prediction),
        }}, indent=2))


if __name__ == "__main__":
    main()
