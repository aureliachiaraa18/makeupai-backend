import io

import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from tensorflow import keras

IMG_SIZE = 128
MODEL_PATH = "makeup_model.keras"
LABELS = {0: "low_visual", 1: "bold"}

app = FastAPI(title="MakeupAI API 💖")

# CORS: sementara allow all untuk testing (nanti bisa dikunci ke domain Vercel)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading model...")
model = keras.models.load_model(MODEL_PATH)
print("Model loaded.")

def preprocess(pil_img: Image.Image) -> np.ndarray:
    img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.array(img).astype("float32") / 255.0
    return np.expand_dims(x, axis=0)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()

    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        return {"error": "Invalid image file. Please upload a JPG/PNG."}

    x = preprocess(img)

    probs = model.predict(x, verbose=0)[0]  # shape (2,)
    idx = int(np.argmax(probs))

    return {
        "label": LABELS[idx],
        "confidence": float(probs[idx]),
        "probs": {
            "low_visual": float(probs[0]),
            "bold": float(probs[1]),
        },
    }
