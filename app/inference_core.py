import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO


DEFAULT_MODEL_PATH = "yolov11m_finetune.pt"
DEFAULT_MAX_LONG_SIDE = 1280

_CACHED_MODEL: Optional[YOLO] = None


def resolve_device() -> str:
    """Pick CUDA if available."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_model_path() -> str:
    return os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)


def get_max_long_side() -> int:
    raw_value = os.getenv("MAX_LONG_SIDE", str(DEFAULT_MAX_LONG_SIDE))
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError("MAX_LONG_SIDE must be an integer") from exc


def get_model() -> YOLO:
    """Load YOLO model once."""
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL

    model_path = get_model_path()
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model weights not found at '{model_path}'. Set MODEL_PATH to a valid YOLO .pt file."
        )

    model = YOLO(model_path)
    model.to(resolve_device())
    _CACHED_MODEL = model
    return model


def to_rgb_array(image: Any) -> np.ndarray:
    """Ensure numpy RGB uint8."""
    if image is None:
        raise ValueError("No image provided")

    if isinstance(image, Image.Image):
        img = image.convert("RGB")
        return np.array(img, dtype=np.uint8)

    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Image must be grayscale, RGB, or RGBA")
    return arr.astype(np.uint8)


def resize_long_side(image_rgb: np.ndarray, max_long_side: int = DEFAULT_MAX_LONG_SIDE) -> np.ndarray:
    """Limit long side for faster inference, keep aspect ratio."""
    h, w = image_rgb.shape[:2]
    long_side = max(h, w)
    if long_side <= max_long_side:
        return image_rgb

    scale = max_long_side / float(long_side)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def preprocess_image(image: Any) -> np.ndarray:
    """Minimal preprocessing for robustness."""
    rgb = to_rgb_array(image)
    return resize_long_side(rgb, max_long_side=get_max_long_side())


def run_detection(
    image: Any,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Run YOLO and return annotated image plus structured detections."""
    model = get_model()
    input_rgb = preprocess_image(image)

    results = model.predict(
        source=input_rgb,
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False,
    )
    res = results[0]

    annotated_bgr = res.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    detections: List[Dict[str, Any]] = []
    names = res.names if hasattr(res, "names") and res.names else getattr(model, "names", {})
    if res.boxes is not None and len(res.boxes) > 0:
        for box in res.boxes:
            x_min, y_min, x_max, y_max = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            cls_id = int(box.cls[0].item()) if box.cls is not None else -1
            conf = float(box.conf[0].item()) if box.conf is not None else 0.0
            detections.append(
                {
                    "class": names.get(cls_id, str(cls_id)),
                    "confidence": round(conf, 4),
                    "bbox": {
                        "x_min": x_min,
                        "y_min": y_min,
                        "x_max": x_max,
                        "y_max": y_max,
                    },
                }
            )

    return annotated_rgb, detections


def format_detections(detections: List[Dict[str, Any]]) -> str:
    if not detections:
        return "No detections found."

    lines = ["Detections found:\n"]
    for i, det in enumerate(detections, 1):
        bbox = det["bbox"]
        lines.append(
            f"{i}. {det['class']} (confidence: {det['confidence']:.2%})\n"
            f"   Bounding box: ({bbox['x_min']}, {bbox['y_min']}) to ({bbox['x_max']}, {bbox['y_max']})"
        )
    return "\n\n".join(lines)


def run_inference(
    image: Any,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> Tuple[np.ndarray, str]:
    """Run YOLO and return annotated image plus readable detections text for Gradio."""
    annotated_rgb, detections = run_detection(image, conf_threshold, iou_threshold)
    return annotated_rgb, format_detections(detections)
