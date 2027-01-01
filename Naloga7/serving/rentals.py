import pandas as pd

DATE_FORMAT = "%d/%m/%Y"
IMPUTE_COLUMNS = [
    "hour", "temperature", "humidity", "wind_speed", "visibility",
    "solar_radiation", "rainfall", "snowfall",
]
POWER_COLUMNS = ["solar_radiation", "wind_speed"]
CATEGORY_COLUMNS = ["seasons", "holiday", "work_hours"]
RAW_COLUMNS = [
    "date", "hour", "temperature", "humidity", "wind_speed", "visibility",
    "dew_point_temperature", "solar_radiation", "rainfall", "snowfall",
    *CATEGORY_COLUMNS,
]
DEW_POINT = "dew_point_temperature"


def build_features(raw: pd.DataFrame, advanced: bool) -> pd.DataFrame:
    features = raw.loc[:, RAW_COLUMNS].copy()
    date = pd.to_datetime(features.pop("date"), format=DATE_FORMAT)
    features["day"] = date.dt.day
    features["month"] = date.dt.month
    features["year"] = date.dt.year
    if advanced:
        features["is_weekend"] = (date.dt.dayofweek >= 5).astype(int)
        rush_hours = features["hour"].isin([7, 8, 9, 17, 18, 19])
        features["is_rush_hour"] = ((features["is_weekend"] == 0) & rush_hours).astype(int)
        features["temp_humidity_comfort"] = features["temperature"] * (1 - features["humidity"] / 100)
    features[DEW_POINT] = features[DEW_POINT].astype(float)
    return features


def encode_categories(features: pd.DataFrame, categories: dict) -> pd.DataFrame:
    features = features.copy()
    for column, levels in categories.items():
        features[column] = pd.Categorical(features[column], categories=levels)
    return pd.get_dummies(features, columns=CATEGORY_COLUMNS, drop_first=True)


def apply_advanced_weather(features, imputer, power):
    features = features.copy()
    missing = features[DEW_POINT].isna()
    if missing.any():
        features.loc[missing, DEW_POINT] = imputer.predict(features.loc[missing, IMPUTE_COLUMNS])
    transformed = power.transform(features[POWER_COLUMNS])
    for index, column in enumerate(POWER_COLUMNS):
        features[column] = transformed[:, index]
    return features


def prepare_rentals(raw: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    features = build_features(raw, advanced=artifact["advanced"])
    if artifact["advanced"]:
        features = apply_advanced_weather(features, artifact["imputer"], artifact["power"])
    else:
        features[DEW_POINT] = features[DEW_POINT].fillna(artifact["dew_point_mean"])

    encoded = encode_categories(features, artifact["categories"])
    encoded = encoded.loc[:, artifact["encoded_columns"]]
    if artifact["advanced"]:
        encoded = pd.DataFrame(
            artifact["scaler"].transform(encoded),
            columns=encoded.columns,
            index=encoded.index,
        )
    return encoded.loc[:, artifact["selected_columns"]]
