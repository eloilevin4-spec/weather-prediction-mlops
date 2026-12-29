"""
Prétraitement des données météorologiques.
"""
import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/weatherHistory.csv")
PROCESSED_PATH = Path("data/processed/weather_clean.csv")


def load_data(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={
        "Temperature (C)": "temperature",
        "Apparent Temperature (C)": "apparent_temperature",
        "Humidity": "humidity",
        "Wind Speed (km/h)": "wind_speed",
        "Wind Bearing (degrees)": "wind_bearing",
        "Visibility (km)": "visibility",
        "Pressure (millibars)": "pressure",
        "Precip Type": "precip_type",
        "Formatted Date": "date",
    })

    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)

    df = df.drop(columns=["Summary", "Daily Summary", "Loud Cover"], errors="ignore")

    df["precip_type"] = df["precip_type"].fillna("unknown")
    df["precip_type"] = df["precip_type"].map({"rain": 1, "snow": 0, "unknown": 0})

    df = df.dropna(subset=["temperature", "humidity", "pressure", "wind_speed", "visibility"])

    df["target_temp_next_day"] = df["temperature"].shift(-1)
    df = df.dropna(subset=["target_temp_next_day"]).reset_index(drop=True)

    return df


def save_data(df: pd.DataFrame, path: Path = PROCESSED_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"✅ Données nettoyées sauvegardées : {path} ({len(df)} lignes)")


if __name__ == "__main__":
    df = load_data()
    print(f"📥 Données brutes : {df.shape}")
    df_clean = clean_data(df)
    save_data(df_clean)