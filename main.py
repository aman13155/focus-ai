
import os
import gc
import io
import uuid
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models.segmentation import deeplabv3_resnet50

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware


# --------------------------------------------------
# Memory / CPU settings
# --------------------------------------------------

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

torch.set_num_threads(1)

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "model.pth")))
INDEX_PATH = BASE_DIR / "templates" / "index.html"
RESULT_DIR = Path("/tmp/focus_results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
INPUT_SIZE = 256

model = None
model_lock = threading.Lock()
inference_lock = threading.Lock()


# --------------------------------------------------
# FastAPI
# --------------------------------------------------

app = FastAPI(
    title="FOCUS Cardiac Segmentation",
    description="DeepLabV3+ style fetal ultrasound segmentation demo",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Model loading
# --------------------------------------------------

def load_checkpoint(path):
    """
    Load checkpoint using mmap when supported.
    Fall back to normal CPU loading if necessary.
    """

    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except (TypeError, RuntimeError, ValueError):
        return torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )


def get_model():
    """
    Lazy-load model once.
    assign=True can reduce checkpoint/model copy overhead
    when supported by the installed PyTorch version.
    """

    global model

    if model is not None:
        return model

    with model_lock:
        if model is not None:
            return model

        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Model checkpoint not found: {MODEL_PATH}"
            )

        net = deeplabv3_resnet50(
            weights=None,
            weights_backbone=None,
            num_classes=2,
            aux_loss=None,
        )

        checkpoint = load_checkpoint(MODEL_PATH)

        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        # Handle DataParallel checkpoints
        if isinstance(state_dict, dict):
            if any(k.startswith("module.") for k in state_dict.keys()):
                state_dict = {
                    k.replace("module.", "", 1): v
                    for k, v in state_dict.items()
                }

        try:
            net.load_state_dict(state_dict, assign=True)
        except TypeError:
            net.load_state_dict(state_dict)

        del checkpoint
        del state_dict
        gc.collect()

        net.to(DEVICE)
        net.eval()

        model = net

        return model


# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

def preprocess_image(image):
    resized = image.resize(
        (INPUT_SIZE, INPUT_SIZE),
        Image.Resampling.BILINEAR,
    )

    arr = np.asarray(resized, dtype=np.float32) / 255.0

    # ImageNet normalization
    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32,
    )
    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32,
    )

    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))

    tensor = torch.from_numpy(arr).unsqueeze(0)

    return tensor


# --------------------------------------------------
# Segmentation and result creation
# --------------------------------------------------

def create_results(image, logits):
    """
    Output channel 0 = cardiac
    Output channel 1 = thorax
    """

    probs = torch.sigmoid(logits)[0]

    cardiac = (probs[0] >= 0.5).cpu().numpy().astype(np.uint8)
    thorax = (probs[1] >= 0.5).cpu().numpy().astype(np.uint8)

    # Resize binary masks with nearest-neighbor interpolation
    cardiac_img = Image.fromarray(cardiac * 255)
    thorax_img = Image.fromarray(thorax * 255)

    cardiac_img = cardiac_img.resize(
        image.size,
        Image.Resampling.NEAREST,
    )
    thorax_img = thorax_img.resize(
        image.size,
        Image.Resampling.NEAREST,
    )

    cardiac_mask = np.asarray(cardiac_img) > 0
    thorax_mask = np.asarray(thorax_img) > 0

    # Colored masks
    cardiac_rgb = np.zeros(
        (image.height, image.width, 3),
        dtype=np.uint8,
    )
    cardiac_rgb[cardiac_mask] = [255, 65, 85]

    thorax_rgb = np.zeros(
        (image.height, image.width, 3),
        dtype=np.uint8,
    )
    thorax_rgb[thorax_mask] = [55, 220, 130]

    overlay = np.asarray(image.convert("RGB")).copy()

    cardiac_only = cardiac_mask & ~thorax_mask
    thorax_only = thorax_mask & ~cardiac_mask
    overlap = cardiac_mask & thorax_mask

    overlay[cardiac_only] = (
        0.55 * overlay[cardiac_only]
        + 0.45 * np.array([255, 65, 85])
    ).astype(np.uint8)

    overlay[thorax_only] = (
        0.55 * overlay[thorax_only]
        + 0.45 * np.array([55, 220, 130])
    ).astype(np.uint8)

    overlay[overlap] = (
        0.45 * overlay[overlap]
        + 0.30 * np.array([255, 65, 85])
        + 0.25 * np.array([55, 220, 130])
    ).astype(np.uint8)

    return (
        Image.fromarray(cardiac_rgb),
        Image.fromarray(thorax_rgb),
        Image.fromarray(overlay),
    )


# --------------------------------------------------
# Routes
# --------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def home():
    if not INDEX_PATH.exists():
        return HTMLResponse(
            "<h2>FOCUS application</h2>"
            "<p>index.html was not found.</p>",
            status_code=200,
        )

    return HTMLResponse(
        INDEX_PATH.read_text(encoding="utf-8")
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "checkpoint_exists": MODEL_PATH.exists(),
        "checkpoint": MODEL_PATH.name,
        "device": str(DEVICE),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided",
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty",
        )

    try:
        image = Image.open(io.BytesIO(content))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image",
        )

    # Prevent huge uploads from exhausting memory
    if image.width > 3000 or image.height > 3000:
        image.thumbnail(
            (3000, 3000),
            Image.Resampling.LANCZOS,
        )

    try:
        net = get_model()

        input_tensor = preprocess_image(image)

        # Prevent simultaneous inference requests from
        # multiplying activation memory.
        with inference_lock:
            with torch.inference_mode():
                output = net(input_tensor)

                logits = output["out"]

                cardiac_img, thorax_img, overlay_img = (
                    create_results(image, logits)
                )

        del input_tensor
        del output
        del logits
        gc.collect()

    except Exception as exc:
        gc.collect()
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(exc)}",
        )

    # Keep only this request's result files
    for old_file in RESULT_DIR.glob("*"):
        try:
            old_file.unlink()
        except OSError:
            pass

    result_id = uuid.uuid4().hex

    original_path = RESULT_DIR / f"{result_id}_original.png"
    cardiac_path = RESULT_DIR / f"{result_id}_cardiac.png"
    thorax_path = RESULT_DIR / f"{result_id}_thorax.png"
    overlay_path = RESULT_DIR / f"{result_id}_overlay.png"

    image.save(original_path, format="PNG")
    cardiac_img.save(cardiac_path, format="PNG")
    thorax_img.save(thorax_path, format="PNG")
    overlay_img.save(overlay_path, format="PNG")

    del cardiac_img
    del thorax_img
    del overlay_img
    gc.collect()

    return JSONResponse(
        {
            "success": True,
            "id": result_id,
            "original_url": f"/result/{result_id}/original",
            "cardiac_url": f"/result/{result_id}/cardiac",
            "thorax_url": f"/result/{result_id}/thorax",
            "overlay_url": f"/result/{result_id}/overlay",
        }
    )


@app.get("/result/{result_id}/{kind}")
async def get_result(result_id: str, kind: str):
    if kind not in {
        "original",
        "cardiac",
        "thorax",
        "overlay",
    }:
        raise HTTPException(
            status_code=404,
            detail="Unknown result type",
        )

    path = RESULT_DIR / f"{result_id}_{kind}.png"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Result not found. Please run prediction again.",
        )

    return FileResponse(
        path,
        media_type="image/png",
    )


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse({}, status_code=204)
