import base64
import io
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from app.inference_core import get_model, get_model_path, resolve_device, run_detection


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MEDICAL_DISCLAIMER = (
    "This API is for educational and portfolio demonstration purposes only and is not a medical diagnosis tool."
)

app = FastAPI(
    title="Brain Tumor Detection YOLO11 API",
    description="FastAPI service for YOLO11 brain tumor detection inference.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> Dict[str, str]:
    return {
        "name": "Brain Tumor Detection YOLO11 API",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    model_loaded = True
    try:
        get_model()
    except FileNotFoundError:
        model_loaded = False
    except Exception:
        model_loaded = False

    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "device": resolve_device(),
        "model_path": get_model_path(),
        "medical_disclaimer": MEDICAL_DISCLAIMER,
    }


@app.post("/predict")
async def predict(
    file: Optional[UploadFile] = File(default=None),
    conf_threshold: float = Form(default=0.25, ge=0.0, le=1.0),
    iou_threshold: float = Form(default=0.45, ge=0.0, le=1.0),
    return_image: bool = Form(default=True),
) -> Dict[str, Any]:
    if file is None:
        raise HTTPException(status_code=400, detail="Image file is required.")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the 10MB limit.")

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc

    try:
        annotated_rgb, detections = run_detection(image, conf_threshold, iou_threshold)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    annotated_image_base64 = None
    if return_image:
        output = io.BytesIO()
        Image.fromarray(annotated_rgb).save(output, format="PNG")
        encoded = base64.b64encode(output.getvalue()).decode("utf-8")
        annotated_image_base64 = f"data:image/png;base64,{encoded}"

    return {
        "success": True,
        "model": "YOLO11 Brain Tumor Detection",
        "device": resolve_device(),
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "detections": detections,
        "num_detections": len(detections),
        "annotated_image_base64": annotated_image_base64,
        "medical_disclaimer": MEDICAL_DISCLAIMER,
    }
