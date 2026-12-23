from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pump_predictor.predict import load_bundle, predict_status

app = FastAPI(title="Tanzania Water Pump Predictor API", version="1.0.0")

load_bundle()  # pakia modeli server inapoanza, ili ombi la kwanza lisichelewe


class PumpInput(BaseModel):
    """Taarifa za pampu. Zote ni hiari; zisizotolewa hutumia defaults za modeli."""
    region: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    gps_height: float | None = None
    basin: str | None = None
    population: int | None = Field(default=None, ge=0)
    quantity: str | None = None
    waterpoint_type: str | None = None
    extraction_type: str | None = None
    source: str | None = None
    water_quality: str | None = None
    construction_year: int | None = Field(default=None, ge=1960, le=2013)
    management: str | None = None
    payment: str | None = None
    permit: str | None = None
    amount_tsh: float | None = Field(default=None, ge=0)
    scheme_management: str | None = None
    public_meeting: str | None = None


class PredictionOutput(BaseModel):
    prediction: str
    probabilities: dict[str, float]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/regions")
def regions() -> list[str]:
    return sorted(load_bundle()["region_info"].keys())


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PumpInput):
    inputs = payload.model_dump(exclude_none=True)  # ondoa vilivyoachwa wazi

    region = inputs.get("region")
    if region is not None and region not in load_bundle()["region_info"]:
        raise HTTPException(status_code=422, detail=f"Unknown region: {region}")
    options = load_bundle()["options"]
    for field , value in inputs.items():
        valid = options.get(field)
        if valid is not None and isinstance(value, str) and value not in valid:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid value '{value}' for '{field}'. Valid values: {valid}",
            )

    return predict_status(inputs)