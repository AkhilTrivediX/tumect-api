from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
from io import BytesIO
import base64
import requests
from PIL import Image

app = FastAPI()

# Load your model
model = tf.keras.models.load_model("model.keras")
classes = ["glioma", "meningioma", "notumor", "pituitary"]

# Request body schema
class ImageRequest(BaseModel):
    uri: str = None
    b64: str = None

@app.post("/predict")
def predict(req: ImageRequest):
    try:
        # If base64 image is provided
        if req.b64:
            # Remove data:image/...;base64, if present
            b64_data = req.b64.split(",")[-1]
            img = Image.open(BytesIO(base64.b64decode(b64_data))).convert("L").resize((168,168))
        
        # If URL is provided
        elif req.uri:
            headers = {"User-Agent": "Mozilla/5.0"}  # avoids site blocks
            resp = requests.get(req.uri, headers=headers, stream=True)
            resp.raw.decode_content = True
            img = Image.open(resp.raw).convert("L").resize((168,168))
        
        else:
            return {"error": "No image provided"}

        # Preprocess and predict
        arr = np.expand_dims(np.array(img)/255.0, axis=(0,-1))
        preds = model.predict(arr)
        idx = int(np.argmax(preds))

        return {"class": classes[idx], "confidence": float(np.max(preds))}

    except Exception as e:
        return {"error": str(e)}
