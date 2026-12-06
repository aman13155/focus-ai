
import gc
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.transforms.functional import to_tensor, normalize

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pth"
DEVICE = torch.device("cpu")
IMAGE_SIZE = 256

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

app = FastAPI(title="FOCUS Ultrasound Segmentation")

# --------------------------------------------------
# MODEL
# --------------------------------------------------
model = deeplabv3_resnet50(
    weights=None,
    weights_backbone=None,
    num_classes=2
)

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model checkpoint missing: {MODEL_PATH}")

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

if isinstance(checkpoint, dict):
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
else:
    raise RuntimeError("Unsupported checkpoint format")

if any(k.startswith("module.") for k in state_dict):
    state_dict = {
        k.replace("module.", "", 1): v
        for k, v in state_dict.items()
    }

model.load_state_dict(state_dict)

del checkpoint, state_dict
gc.collect()

model.to(DEVICE)
model.eval()

# --------------------------------------------------
# PREPROCESS
# --------------------------------------------------
def preprocess(image):
    original_size = image.size

    resized = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    tensor = to_tensor(resized)

    tensor = normalize(
        tensor,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    return tensor.unsqueeze(0), original_size


# --------------------------------------------------
# INFERENCE
# --------------------------------------------------
def predict_mask(image):
    tensor, original_size = preprocess(image)

    with torch.inference_mode():
        output = model(tensor)["out"]

        output = torch.nn.functional.interpolate(
            output,
            size=(original_size[1], original_size[0]),
            mode="bilinear",
            align_corners=False
        )

        prediction = output.argmax(dim=1)[0]
        prediction = prediction.cpu().numpy().astype(np.uint8)

    # Binary 2-class model:
    # 0 = background
    # 1 = foreground
    foreground = (prediction == 1).astype(np.uint8) * 255

    return foreground


# --------------------------------------------------
# IMAGE HELPERS
# --------------------------------------------------
def array_to_png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def create_overlay(original, mask):
    original_array = np.asarray(original.convert("RGB")).astype(np.float32)

    overlay = original_array.copy()
    region = mask > 0

    red = np.array([255, 45, 55], dtype=np.float32)

    overlay[region] = (
        0.55 * original_array[region]
        + 0.45 * red
    )

    return np.clip(overlay, 0, 255).astype(np.uint8)


async def read_upload(file):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        return image
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to read uploaded image."
        )


# --------------------------------------------------
# HOMEPAGE
# --------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def home():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">

<title>FOCUS | Ultrasound Segmentation</title>

<style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    padding: 35px 16px;
    background: #0b1220;
    color: #edf4ff;
    font-family: Arial, sans-serif;
}

.container {
    max-width: 1050px;
    margin: auto;
}

header {
    text-align: center;
    margin-bottom: 32px;
}

.logo {
    font-size: 38px;
    font-weight: bold;
    color: #35e0bd;
    letter-spacing: 5px;
}

.subtitle {
    color: #a8b7cc;
}

.panel {
    background: #172338;
    border: 1px solid #293b56;
    border-radius: 18px;
    padding: 28px;
    margin-bottom: 24px;
}

.upload {
    text-align: center;
}

input[type=file] {
    max-width: 100%;
    padding: 14px;
    margin: 18px 0;
    background: #0e192b;
    border-radius: 10px;
}

button {
    padding: 14px 24px;
    background: #24d2ae;
    color: #061b18;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    cursor: pointer;
}

button:hover {
    background: #4be8c9;
}

button:disabled {
    opacity: 0.6;
    cursor: wait;
}

.status {
    color: #73e9cf;
    margin-top: 20px;
}

.results {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 20px;
}

.result-card {
    background: #101b2d;
    padding: 16px;
    border-radius: 12px;
    min-width: 0;
}

.result-card img {
    width: 100%;
    height: auto;
    border-radius: 8px;
    background: #000;
}

.download {
    display: inline-block;
    color: #70e9d0;
    margin-top: 12px;
}

footer {
    text-align: center;
    color: #71839e;
    padding: 20px;
}
</style>
</head>

<body>
<div class="container">

<header>
    <div class="logo">FOCUS</div>
    <h1>Fetal Ultrasound Segmentation</h1>
    <p class="subtitle">
        AI-assisted ultrasound foreground segmentation demonstration
    </p>
</header>

<section class="panel upload">
    <h2>Upload Ultrasound Image</h2>
    <p>Select an image to generate a predicted segmentation overlay.</p>

    <form id="form">
        <input type="file" id="file" accept="image/*" required>
        <br>
        <button id="submit" type="submit">Run Segmentation</button>
    </form>

    <div class="status" id="status"></div>
</section>

<section class="panel" id="results" style="display:none">
    <h2>Prediction Results</h2>

    <div class="results">

        <div class="result-card">
            <h3>Original Ultrasound</h3>
            <img id="original">
        </div>

        <div class="result-card">
            <h3>Predicted Foreground Mask</h3>
            <img id="mask">
            <a class="download" id="maskDownload" download="foreground_mask.png">
                Download mask
            </a>
        </div>

        <div class="result-card">
            <h3>Overlay Visualization</h3>
            <img id="overlay">
            <a class="download" id="overlayDownload" download="overlay.png">
                Download overlay
            </a>
        </div>

    </div>
</section>

<footer>
    FOCUS Research Demonstration · DeepLabV3-ResNet50
</footer>

</div>

<script>
const form = document.getElementById("form");
const fileInput = document.getElementById("file");
const statusBox = document.getElementById("status");
const button = document.getElementById("submit");

form.addEventListener("submit", async function(event) {
    event.preventDefault();

    const file = fileInput.files[0];
    if (!file) return;

    button.disabled = true;
    statusBox.textContent = "Processing image. Please wait...";

    const formData = new FormData();
    formData.append("file", file);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            const message = await response.text();
            throw new Error(message);
        }

        const data = await response.json();

        document.getElementById("original").src =
            URL.createObjectURL(file);

        document.getElementById("mask").src =
            data.mask_url;

        document.getElementById("overlay").src =
            data.overlay_url;

        document.getElementById("maskDownload").href =
            data.mask_url;

        document.getElementById("overlayDownload").href =
            data.overlay_url;

        document.getElementById("results").style.display = "block";
        statusBox.textContent = "Segmentation completed.";

    } catch (error) {
        statusBox.textContent = "Prediction failed: " + error.message;
    } finally {
        button.disabled = false;
    }
});
</script>

</body>
</html>
"""


# --------------------------------------------------
# TEMPORARY RESULT STORAGE
# --------------------------------------------------
# In-memory cache is simple for a demo. Render may restart,
# clearing cached results. For production, use persistent storage.
RESULTS = {}


@app.get("/result/{result_id}/{kind}")
async def get_result(result_id: str, kind: str):
    item = RESULTS.get(result_id)

    if item is None:
        raise HTTPException(status_code=404, detail="Result expired.")

    if kind not in ("mask", "overlay"):
        raise HTTPException(status_code=404, detail="Unknown result type.")

    return StreamingResponse(
        io.BytesIO(item[kind]),
        media_type="image/png"
    )


# --------------------------------------------------
# API
# --------------------------------------------------
@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model": "DeepLabV3-ResNet50",
        "device": "cpu"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = await read_upload(file)

    try:
        mask = predict_mask(image)
        overlay = create_overlay(image, mask)

        mask_buffer = array_to_png(mask)
        overlay_buffer = array_to_png(overlay)

        result_id = str(id(mask_buffer))

        RESULTS[result_id] = {
            "mask": mask_buffer.getvalue(),
            "overlay": overlay_buffer.getvalue()
        }

        return {
            "mask_url": f"/result/{result_id}/mask",
            "overlay_url": f"/result/{result_id}/overlay"
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Segmentation failed: {str(exc)}"
        )
