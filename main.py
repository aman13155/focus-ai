
import io
import os
import uuid

import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from torchvision.models.segmentation import deeplabv3_resnet50

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from torchvision import transforms


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_PATH = os.getenv("MODEL_PATH", "best_model.pth")
IMAGE_SIZE = 256
THRESHOLD = 0.5
MAX_UPLOAD_SIZE = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 8_000_000

DEVICE = torch.device("cpu")

app = FastAPI(title="FOCUS Fetal Ultrasound Segmentation")

torch.set_num_threads(1)

RESULTS = {}


# --------------------------------------------------
# Model
# --------------------------------------------------

model = deeplabv3_resnet50(
    weights=None,
    weights_backbone=None,
    num_classes=2,
    aux_loss=None
)

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        f"Checkpoint not found: {MODEL_PATH}. "
        "Set MODEL_PATH to your trained checkpoint."
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()


# --------------------------------------------------
# Preprocessing
# --------------------------------------------------

preprocess = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# Inference
# --------------------------------------------------

def predict_masks(image: Image.Image):

    original_size = image.size

    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        output = model(input_tensor)["out"]

        # Two independent binary channels:
        # Channel 0 = Cardiac
        # Channel 1 = Thorax
        probabilities = torch.sigmoid(output)[0]

        probabilities = torch.nn.functional.interpolate(
            probabilities.unsqueeze(0),
            size=(original_size[1], original_size[0]),
            mode="bilinear",
            align_corners=False
        )[0]

        probabilities = probabilities.cpu().numpy()

    cardiac_mask = (
        probabilities[0] >= THRESHOLD
    ).astype(np.uint8) * 255

    thorax_mask = (
        probabilities[1] >= THRESHOLD
    ).astype(np.uint8) * 255

    return cardiac_mask, thorax_mask


# --------------------------------------------------
# Mask and overlay generation
# --------------------------------------------------

def mask_to_png(mask):

    image = Image.fromarray(mask.astype(np.uint8), mode="L")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return buffer


def create_overlay(image, cardiac_mask, thorax_mask):

    base = np.asarray(image.convert("RGB")).astype(np.float32)

    cardiac = cardiac_mask > 0
    thorax = thorax_mask > 0

    # Cardiac: red
    # Thorax: green
    # Overlap: naturally appears yellow
    colors = np.zeros_like(base)

    colors[cardiac] = [255, 40, 40]
    colors[thorax] = [40, 255, 80]
    colors[cardiac & thorax] = [255, 230, 0]

    combined = cardiac | thorax

    alpha = 0.45

    base[combined] = (
        (1 - alpha) * base[combined]
        + alpha * colors[combined]
    )

    base = np.clip(base, 0, 255).astype(np.uint8)

    return Image.fromarray(base, mode="RGB")


def image_to_png(image):

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return buffer


# --------------------------------------------------
# Upload handling
# --------------------------------------------------

async def read_upload(file: UploadFile):

    contents = await file.read()

    if not contents:
        raise HTTPException(400, "Uploaded file is empty.")

    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            413,
            "Image exceeds the 12 MB upload limit."
        )

    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
        image = image.convert("RGB")
    except Exception:
        raise HTTPException(
            400,
            "Please upload a valid PNG, JPG, or JPEG image."
        )

    width, height = image.size

    if width * height > MAX_IMAGE_PIXELS:
        raise HTTPException(
            413,
            "Image resolution is too large."
        )

    return image


# --------------------------------------------------
# Frontend
# --------------------------------------------------

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>FOCUS | Fetal Cardiac Segmentation</title>

<style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: Inter, Arial, sans-serif;
    background: #07111f;
    color: #e8f0ff;
}

header {
    padding: 28px 7%;
    border-bottom: 1px solid #20334b;
    background: #0b1728;
}

header h1 {
    margin: 0;
    letter-spacing: 2px;
}

header p {
    color: #91a7c4;
}

main {
    width: 90%;
    max-width: 1150px;
    margin: 40px auto;
}

.panel {
    background: #101e31;
    padding: 26px;
    border: 1px solid #243951;
    border-radius: 16px;
    margin-bottom: 25px;
}

input, button {
    padding: 13px;
    border-radius: 8px;
    border: 0;
}

input {
    max-width: 100%;
    background: #eaf1fa;
}

button {
    background: #54d6b2;
    color: #06121c;
    font-weight: bold;
    cursor: pointer;
    margin-top: 12px;
}

button:disabled {
    opacity: 0.5;
    cursor: wait;
}

.grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 20px;
}

.card {
    background: #101e31;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #243951;
    min-width: 0;
}

.card img {
    width: 100%;
    border-radius: 8px;
    background: #020812;
}

.card h3 {
    margin-top: 5px;
}

a {
    color: #54d6b2;
    display: inline-block;
    margin-top: 12px;
}

#status {
    margin-top: 16px;
    color: #54d6b2;
    overflow-wrap: anywhere;
}

footer {
    padding: 30px;
    text-align: center;
    color: #8499b5;
}
</style>
</head>

<body>

<header>
    <h1>FOCUS</h1>
    <p>Fetal Ultrasound Cardiac and Thoracic Segmentation</p>
</header>

<main>

<section class="panel">
    <h2>AI Segmentation</h2>
    <p>
        Upload a fetal four-chamber ultrasound image to generate
        cardiac and thorax segmentation masks.
    </p>

    <form id="uploadForm">
        <input
            type="file"
            id="file"
            accept="image/png,image/jpeg"
            required
        >
        <br>
        <button id="submitButton" type="submit">
            Run Segmentation
        </button>
    </form>

    <div id="status"></div>
</section>

<section id="results" class="grid" style="display:none">

    <div class="card">
        <h3>Original Ultrasound</h3>
        <img id="original" alt="Original ultrasound">
    </div>

    <div class="card">
        <h3>Cardiac Mask</h3>
        <img id="cardiac" alt="Cardiac segmentation mask">
        <a id="cardiacDownload" download="cardiac_mask.png">
            Download Cardiac Mask
        </a>
    </div>

    <div class="card">
        <h3>Thorax Mask</h3>
        <img id="thorax" alt="Thorax segmentation mask">
        <a id="thoraxDownload" download="thorax_mask.png">
            Download Thorax Mask
        </a>
    </div>

    <div class="card">
        <h3>Combined Overlay</h3>
        <img id="overlay" alt="Combined segmentation overlay">
        <a id="overlayDownload" download="segmentation_overlay.png">
            Download Overlay
        </a>
    </div>

</section>

</main>

<footer>
    FOCUS | Research Demonstration | DeepLabV3-ResNet50
</footer>

<script>
const form = document.getElementById("uploadForm");
const statusText = document.getElementById("status");
const submitButton = document.getElementById("submitButton");

form.addEventListener("submit", async function(event) {

    event.preventDefault();

    const fileInput = document.getElementById("file");
    const file = fileInput.files[0];

    if (!file) {
        statusText.textContent = "Please select an image.";
        return;
    }

    const originalURL = URL.createObjectURL(file);

    document.getElementById("original").src = originalURL;

    const formData = new FormData();
    formData.append("file", file);

    statusText.textContent = "Running model inference...";
    submitButton.disabled = true;

    try {

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed");
        }

        document.getElementById("cardiac").src = data.cardiac_url;
        document.getElementById("thorax").src = data.thorax_url;
        document.getElementById("overlay").src = data.overlay_url;

        document.getElementById("cardiacDownload").href =
            data.cardiac_url;

        document.getElementById("thoraxDownload").href =
            data.thorax_url;

        document.getElementById("overlayDownload").href =
            data.overlay_url;

        document.getElementById("results").style.display = "grid";

        statusText.textContent = "Segmentation completed successfully.";

    } catch (error) {

        statusText.textContent = "Error: " + error.message;

    } finally {

        submitButton.disabled = false;
    }
});
</script>

</body>
</html>
"""


# --------------------------------------------------
# Routes
# --------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML


@app.get("/health")
async def health():
    return {"status": "ok", "model": "DeepLabV3-ResNet50"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image = await read_upload(file)

    try:
        cardiac_mask, thorax_mask = predict_masks(image)

        overlay = create_overlay(
            image,
            cardiac_mask,
            thorax_mask
        )

        cardiac_png = mask_to_png(cardiac_mask).getvalue()
        thorax_png = mask_to_png(thorax_mask).getvalue()
        overlay_png = image_to_png(overlay).getvalue()

        result_id = uuid.uuid4().hex

        # Keep only the latest result to limit memory usage
        RESULTS.clear()

        RESULTS[result_id] = {
            "cardiac": cardiac_png,
            "thorax": thorax_png,
            "overlay": overlay_png
        }

        return {
            "cardiac_url": f"/result/{result_id}/cardiac",
            "thorax_url": f"/result/{result_id}/thorax",
            "overlay_url": f"/result/{result_id}/overlay"
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Segmentation failed: {str(exc)}"
        )


@app.get("/result/{result_id}/{kind}")
async def get_result(result_id: str, kind: str):

    if kind not in ["cardiac", "thorax", "overlay"]:
        raise HTTPException(404, "Unknown result type.")

    result = RESULTS.get(result_id)

    if result is None:
        raise HTTPException(
            404,
            "Result expired. Please upload the image again."
        )

    return StreamingResponse(
        io.BytesIO(result[kind]),
        media_type="image/png",
        headers={
            "Content-Disposition": f'inline; filename="{kind}.png"'
        }
    )
