from pathlib import Path

import joblib
import pandas as pd

# Njia ya modeli: tafuta pump_model.joblib kwenye folda ya mradi (juu ya package hii)
MODEL_PATH = Path(__file__).resolve().parent.parent / "pump_model.joblib"

_bundle = None  # hapa tutahifadhi bundle baada ya kuipakia mara ya kwanza


def load_bundle() -> dict:
    """Pakia bundle ya modeli mara moja tu, kisha itumie tena."""
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def build_row(inputs: dict) -> dict:
    """Unganisha pembejeo za mtumiaji na thamani za msingi (defaults) za modeli."""
    bundle = load_bundle()
    defaults = bundle["defaults"]
    region_info = bundle["region_info"]

    row = dict(defaults)                                   # anza na defaults zote
    region = inputs.get("region", defaults["region"])      # mkoa uliochaguliwa
    info = region_info[region]

    row["region"] = region
    row["region_code"] = info["region_code"]
    row["district_code"] = info["district_code"]
    row["latitude"] = info["latitude"]
    row["longitude"] = info["longitude"]
    row["gps_height"] = info["gps_height"]

    row.update(inputs)                                     # pembejeo za mtumiaji zinashinda

    year_recorded = int(defaults["year_recorded"])
    row["year_recorded"] = year_recorded
    row["pump_age"] = max(year_recorded - int(row["construction_year"]), 0)
    return row


def predict_status(inputs: dict) -> dict:
    """Pokea pembejeo za pampu, rudisha utabiri na uwezekano wa kila darasa."""
    bundle = load_bundle()
    model = bundle["model"]
    columns = bundle["columns"]

    row_df = pd.DataFrame([build_row(inputs)])
    encoded = pd.get_dummies(row_df, dtype=int).reindex(columns=columns, fill_value=0)

    prediction = str(model.predict(encoded)[0])
    probabilities = model.predict_proba(encoded)[0]

    return {
        "prediction": prediction,
        "probabilities": {str(c): float(p) for c, p in zip(model.classes_, probabilities)},
    }