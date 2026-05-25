---
title: Brain Tumor Detection API
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
suggested_hardware: cpu-basic
---

# Brain Tumor Detection with YOLO11

This project demonstrates a fine-tuned YOLO11 model for detecting brain tumors in MRI/CT scan images. It includes the original Gradio inference UI, a training notebook, and a deployable FastAPI backend suitable for Hugging Face Docker Spaces and external portfolio usage.

Medical disclaimer: This API is for educational and portfolio demonstration purposes only and is not a medical diagnosis tool.

## Features

- YOLO11 brain tumor object detection using a fine-tuned model.
- FastAPI service with `/health`, `/predict`, and Swagger docs at `/docs`.
- Original Gradio UI preserved in `app/inference_ui.py`.
- CUDA support when available, with CPU fallback.
- Docker-ready deployment on `0.0.0.0:7860`.

## Installation

### Gradio UI

```bash
pip install -r requirements.txt
python app/inference_ui.py
```

Open the UI at `http://127.0.0.1:7860`.

### API

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --host 0.0.0.0 --port 7860
```

Open the API docs at `http://127.0.0.1:7860/docs`.

## Configuration

- `MODEL_PATH`: Path to the YOLO `.pt` model file. Default: `yolov11m_finetune.pt`.
- `MAX_LONG_SIDE`: Maximum input image long side before inference. Default: `1280`.
- `HOST`: Host for local app runs. Default for Docker/API: `0.0.0.0`.
- `PORT`: Port for local app runs. Default: `7860`.

The API fails clearly if `MODEL_PATH` does not point to an existing model file.

## API Deployment

### Local API Run

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --host 0.0.0.0 --port 7860
```

### Docker Build

```bash
docker build -t brain-tumor-detection-api .
```

### Docker Run

```bash
docker run --rm -p 7860:7860 -e MODEL_PATH=yolov11m_finetune.pt brain-tumor-detection-api
```

### Hugging Face Spaces

Create a Hugging Face Space with Docker SDK enabled. The included `Dockerfile` exposes port `7860` and starts:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 7860
```

Keep `yolov11m_finetune.pt` in the repository or set `MODEL_PATH` to the deployed model path.

### Health Check

```bash
curl http://127.0.0.1:7860/health
```

Expected output:

```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cpu",
  "model_path": "yolov11m_finetune.pt",
  "medical_disclaimer": "This API is for educational and portfolio demonstration purposes only and is not a medical diagnosis tool."
}
```

### Prediction

```bash
curl -X POST http://127.0.0.1:7860/predict \
  -F "file=@sample.png" \
  -F "conf_threshold=0.25" \
  -F "iou_threshold=0.45" \
  -F "return_image=true"
```

Expected output:

```json
{
  "success": true,
  "model": "YOLO11 Brain Tumor Detection",
  "device": "cpu",
  "conf_threshold": 0.25,
  "iou_threshold": 0.45,
  "detections": [
    {
      "class": "tumor",
      "confidence": 0.95,
      "bbox": {
        "x_min": 0,
        "y_min": 0,
        "x_max": 100,
        "y_max": 100
      }
    }
  ],
  "num_detections": 1,
  "annotated_image_base64": "data:image/png;base64,...",
  "medical_disclaimer": "This API is for educational and portfolio demonstration purposes only and is not a medical diagnosis tool."
}
```

Set `return_image=false` to skip the base64 PNG response.

### Smoke Test Script

```bash
python scripts/test_api.py --base-url http://127.0.0.1:7860
python scripts/test_api.py --base-url http://127.0.0.1:7860 --image sample.png
```

## Project Structure

- `api/`: FastAPI backend service.
- `app/`: Gradio UI and shared inference core.
- `configs/`: Model and training configuration files.
- `notebooks/`: Jupyter notebook for training and experimentation.
- `yolo11_finetune_eval/`: Evaluation artifacts.
- `yolov11m_finetune.pt`: Fine-tuned model weights.
- `requirements.txt`: Gradio UI dependencies.
- `requirements-api.txt`: API deployment dependencies.
- `Dockerfile`: Hugging Face Docker Space deployment entrypoint.

## Training

To retrain or fine-tune the model on your own dataset, refer to `notebooks/yolov11.ipynb`.
