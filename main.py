
import gc
import io
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.transforms.functional import to_tensor, normalize

# ---------------- SETTINGS ----------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pth"
DEVICE = torch.device("cpu")
IMAGE_SIZE = 256

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

app = FastAPI(title="FOCUS Fetal Ultrasound Segmentation")

# ---------------- LOAD MODEL ----------------
model = deeplabv3_resnet50(
    weights=None,
    weights_backbone=None,
    num_classes=2
)

if not MODEL_PATH.exists():
    raise RuntimeError(f"Checkpoint not found: {MODEL_PATH}")

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

# Handle DataParallel checkpoints
if isinstance(state_dict, dict) and any(k.startswith("module.") for k in state_dict):
    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

model.load_state_dict(state_dict)

del checkpoint, state_dict
gc.collect()

model.to(DEVICE)
model.eval()

# ---------------- PREPROCESS ----------------
def preprocess(image: Image.Image):
    original_size = image.size
    resized = image.resize((IMAGE_SIZE, IMAGE_SIZE))

    tensor = to_tensor(resized)
    tensor = normalize(
        tensor,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    return tensor.unsqueeze(0), original_size


def predict_masks(image: Image.Image):
    input_tensor, original_size = preprocess(image)

    with torch.inference_mode():
        output = model(input_tensor)["out"]
        output = torch.nn.functional.interpolate(
            output,
            size=(original_size[1], original_size[0]),
            mode="bilinear",
            align_corners=False
        )
        prediction = output.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    # Assumes class 1 = cardiac and class 2 = thorax.
    # Verify class mapping against your training code.
    cardiac = (prediction == 1).astype(np.uint8) * 255
    thorax = (prediction == 2).astype(np.uint8) * 255

    return cardiac, thorax


def png_response(array, filename):
    image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


# ---------------- ROUTES ----------------
@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
      <title>FOCUS Ultrasound Segmentation</title>
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <style>
        body {
          font-family: Arial, sans-serif;
          background: #101827;
          color: white;
          text-align: center;
          padding: 35px 15px;
        }
        .panel {
          max-width: 650px;
          margin: auto;
          padding: 30px;
          background: #1d293b;
          border-radius: 16px;
        }
        input, button {
          margin: 15px;
          padding: 12px;
          border-radius: 8px;
        }
        button {
          background: #20c7a5;
          border: 0;
          font-weight: bold;
          cursor: pointer;
        }
        #result { margin-top: 20px; color: #a9f5df; }
      </style>
    </head>
    <body>
      <div class="panel">
        <h1>FOCUS</h1>
        <h2>Fetal Ultrasound Segmentation</h2>
        <p>Upload an ultrasound image for cardiac and thorax segmentation.</p>
        <form id="uploadForm">
          <input type="file" id="image" accept="image/*" required>
          <br>
          <button type="submit">Segment Image</button>
        </form>
        <div id="result"></div>
      </div>
      <script>
        document.getElementById("uploadForm").onsubmit = async function(e) {
          e.preventDefault();
          const file = document.getElementById("image").files[0];
          if (!file) return;

          const data = new FormData();
          data.append("file", file);

          const result = document.getElementById("result");
          result.innerText = "Processing image...";

          try {
            const response = await fetch("/predict", {
              method: "POST",
              body: data
            });

            if (!response.ok) {
              result.innerText = "Prediction failed: " + await response.text();
              return;
            }

            const blob = await response.blob();
            const url = URL.createObjectURL(blob);
            result.innerHTML =
              '<p>Segmentation complete.</p>' +
              '<img style="max-width:100%" src="' + url + '">' +
              '<p><a style="color:#a9f5df" href="' + url +
              '" download="segmentation.png">Download segmentation</a></p>';
          } catch (err) {
            result.innerText = "Error: " + err;
          }
        };
      </script>
    </body>
    </html>
    """


@app.get("/health")
async def health():
    return {"status": "healthy", "model": "DeepLabV3-ResNet50", "device": "cpu"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    try:
        cardiac, thorax = predict_masks(image)

        # Create color overlay: cardiac red, thorax green
        overlay = np.zeros((cardiac.shape[0], cardiac.shape[1], 3), dtype=np.uint8)
        overlay[cardiac > 0] = [255, 50, 50]
        overlay[thorax > 0] = [50, 255, 100]

        buffer = io.BytesIO()
        Image.fromarray(overlay).save(buffer, format="PNG")
        buffer.seek(0)

        return StreamingResponse(buffer, media_type="image/png")

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")


@app.post("/predict/cardiac")
async def predict_cardiac(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    cardiac, _ = predict_masks(image)
    return png_response(cardiac, "cardiac_mask.png")


@app.post("/predict/thorax")
async def predict_thorax(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    _, thorax = predict_masks(image)
    return png_response(thorax, "thorax_mask.png")
