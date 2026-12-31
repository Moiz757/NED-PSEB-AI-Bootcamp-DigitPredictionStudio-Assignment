"""Optional FastAPI endpoint:  uvicorn api:app   (then open http://127.0.0.1:8000/docs)"""
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, UploadFile

from inference import load_model, open_image, predict_image

MAX_BYTES = 10 * 1024 * 1024
app = FastAPI(title="Digit Prediction Studio")


@lru_cache(maxsize=1)
def get_model():
    return load_model()


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    """Classify one PNG or JPEG image of a digit."""
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The image is larger than 10 MB.")
    try:
        result = predict_image(open_image(data), get_model())
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(503, "No trained model. Run: python train.py") from error
    return {key: result[key] for key in ("label", "confidence", "probabilities")}
