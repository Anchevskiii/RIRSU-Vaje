import base64
import binascii
import json
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Annotated, Literal

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from serving.image import prepare_image
from serving.rentals import DATE_FORMAT, RAW_COLUMNS, prepare_rentals

MODEL_DIR = Path(__file__).resolve().parent / "models"
WINDOW = 186
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 4_000_000
MAX_BASE64_LENGTH = 4 * ((MAX_IMAGE_BYTES + 2) // 3)

RentalModel = Literal["mlp", "linear"]
ShapeLabel = Literal["circle", "square", "triangle"]
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Nonnegative = Annotated[Number, Field(ge=0)]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RentalInput(Payload):
    date: str = Field(pattern=r"^[0-9]{2}/[0-9]{2}/[0-9]{4}$", examples=["01/12/2017"])
    hour: int = Field(strict=True, ge=0, le=23)
    temperature: Number
    humidity: Annotated[Number, Field(ge=0, le=100)]
    wind_speed: Nonnegative
    visibility: Nonnegative
    dew_point_temperature: Number | None = None
    solar_radiation: Nonnegative
    rainfall: Nonnegative
    snowfall: Nonnegative
    seasons: Literal["Autumn", "Spring", "Summer", "Winter"]
    holiday: Literal["Holiday", "No Holiday"]
    work_hours: Literal["No", "Yes"]

    @field_validator("date")
    @classmethod
    def validate_date(cls, value: str) -> str:
        try:
            datetime.strptime(value, DATE_FORMAT)
        except ValueError as exc:
            raise ValueError("Datum mora biti veljaven koledarski datum.") from exc
        return value


class RentalBatch(Payload):
    instances: list[RentalInput] = Field(min_length=1, max_length=1000)


class ShapeInput(Payload):
    image_base64: str = Field(min_length=1, max_length=MAX_BASE64_LENGTH)


class StandsInput(Payload):
    values: list[Nonnegative] = Field(min_length=WINDOW, max_length=WINDOW)


class NumericPrediction(BaseModel):
    prediction: Number


class ShapePrediction(BaseModel):
    prediction: ShapeLabel


class BatchPrediction(BaseModel):
    predictions: list[Number]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rentals = {
        name: joblib.load(MODEL_DIR / f"rentals_{name}.joblib") for name in ("mlp", "linear")
    }
    app.state.shapes = tf.keras.models.load_model(MODEL_DIR / "shapes.keras", compile=False)
    app.state.shape_info = json.loads((MODEL_DIR / "shapes.json").read_text(encoding="utf-8"))
    app.state.stands = tf.keras.models.load_model(MODEL_DIR / "stands.keras", compile=False)
    app.state.stands_info = joblib.load(MODEL_DIR / "stands.joblib")
    yield


app = FastAPI(title="Napovedna spletna storitev", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exc: RequestValidationError):
    errors = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


def rental_predictions(instances: list[RentalInput], artifact: dict) -> list[float]:
    raw = pd.DataFrame([instance.model_dump() for instance in instances], columns=RAW_COLUMNS)
    try:
        prepared = prepare_rentals(raw, artifact)
        predictions = artifact["model"].predict(prepared)
    except (ValueError, FloatingPointError, OverflowError) as exc:
        raise HTTPException(422, "Vhodnih vrednosti ni mogoče pretvoriti za izbrani model.") from exc
    if not np.isfinite(predictions).all():
        raise HTTPException(422, "Vhodne vrednosti so zunaj numeričnega območja modela.")
    return predictions.tolist()


def decode_image(value: str, size: tuple[int, int]) -> tf.Tensor:
    try:
        data = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(422, "Slika mora biti kodirana v Base64.") from exc

    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(422, "Slika lahko zavzame največ 5 MiB.")
    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG", "GIF", "BMP", "WEBP")) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(422, "Slika lahko vsebuje največ 4 milijone slikovnih pik.")
            if image.format not in {"PNG", "JPEG"}:
                with BytesIO() as buffer:
                    image.convert("L").save(buffer, format="PNG")
                    data = buffer.getvalue()
        return prepare_image(data, size)
    except (
        OSError, SyntaxError, ValueError, Image.DecompressionBombError, tf.errors.InvalidArgumentError
    ) as exc:
        raise HTTPException(422, "Podatkov ni mogoče dekodirati kot sliko.") from exc


@app.post("/predict/bike-rentals", response_model=NumericPrediction)
def predict_rental(body: RentalInput, request: Request, model: RentalModel = "mlp"):
    return {"prediction": rental_predictions([body], request.app.state.rentals[model])[0]}


@app.post("/predict/bike-rentals/batch", response_model=BatchPrediction)
def predict_rental_batch(body: RentalBatch, request: Request, model: RentalModel = "mlp"):
    return {"predictions": rental_predictions(body.instances, request.app.state.rentals[model])}


@app.post("/predict/shapes", response_model=ShapePrediction)
def predict_shape(body: ShapeInput, request: Request):
    info = request.app.state.shape_info
    image = decode_image(body.image_base64, tuple(info["size"]))
    probabilities = request.app.state.shapes(image[None, ...], training=False).numpy()[0]
    return {"prediction": info["labels"][int(np.argmax(probabilities))]}


@app.post("/predict/bike-stands", response_model=NumericPrediction)
def predict_stands(body: StandsInput, request: Request):
    info = request.app.state.stands_info
    raw = np.asarray(body.values, dtype=np.float64).reshape(-1, 1)
    scaler = info["scaler"]
    scaled = scaler.transform(raw).reshape(1, info["window"], 1)
    if np.max(scaled) > np.finfo(np.float32).max:
        raise HTTPException(422, "Vhodne vrednosti so zunaj numeričnega območja modela.")
    forecast = request.app.state.stands(scaled.astype(np.float32), training=False).numpy()
    value = float(scaler.inverse_transform(forecast)[0, 0])
    if not math.isfinite(value):
        raise HTTPException(422, "Vhodne vrednosti so zunaj numeričnega območja modela.")
    return {"prediction": value}
