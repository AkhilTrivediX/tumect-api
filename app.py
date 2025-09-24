from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
from io import BytesIO
import base64
import requests
from PIL import Image

app = FastAPI()
model = tf.keras.models.load_model("model.keras")
classes = ["glioma", "meningioma", "notumor", "pituitary"]

class ImageRequest(BaseModel):
    uri: str = None
    b64: str = None

@app.post("/predict")
def predict(req: ImageRequest):
    try:
        if req.b64:
            img = Image.open(BytesIO(base64.b64decode(req.b64))).convert("L").resize((168,168))
        elif req.uri:
            resp = requests.get(req.uri)
            img = Image.open(BytesIO(resp.content)).convert("L").resize((168,168))
        else:
            return {"error": "No image provided"}

        arr = np.expand_dims(np.array(img)/255.0, axis=(0,-1))
        preds = model.predict(arr)
        idx = int(np.argmax(preds))
        return {"class": classes[idx], "confidence": float(np.max(preds))}
    except Exception as e:
        return {"error": str(e)}
