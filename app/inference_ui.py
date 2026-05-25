import os
from typing import List

import gradio as gr

try:
	from app.inference_core import run_inference
except ModuleNotFoundError:
	from inference_core import run_inference


def example_images(limit: int = 3) -> List[str]:
	"""Collect a few example images if present."""
	candidates: List[str] = []
	for split in ("test", "valid", "train"):
		base = os.path.join("data", "images", split)
		if not os.path.isdir(base):
			continue
		for name in os.listdir(base):
			if name.lower().endswith((".jpg", ".jpeg", ".png")):
				candidates.append(os.path.join(base, name))
				if len(candidates) >= limit:
					return candidates
	return candidates


def build_interface() -> gr.Blocks:
	with gr.Blocks(title="Brain Tumor Detection (YOLO)") as demo:
		gr.Markdown(
			"## Brain Tumor Detection\n"
			"Upload an MRI/CT slice. The model will detect tumor classes and draw boxes.\n"
			"Model: `best.pt` (override via `MODEL_PATH`)."
		)
		with gr.Row():
			with gr.Column(scale=1):
				image_in = gr.Image(type="numpy", label="Upload Image", sources=["upload", "clipboard"])
				conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
				iou = gr.Slider(0.2, 0.95, value=0.45, step=0.05, label="NMS IoU threshold")
				run_btn = gr.Button("Run Detection", variant="primary")
			with gr.Column(scale=1):
				image_out = gr.Image(type="numpy", label="Annotated Image")
				detections_out = gr.Textbox(label="Detections", lines=10, interactive=False)
		run_btn.click(
			fn=run_inference,
			inputs=[image_in, conf, iou],
			outputs=[image_out, detections_out],
			api_name=False,
		)

		examples = example_images()
		if examples:
			gr.Examples(
				examples=examples,
				inputs=[image_in],
				examples_per_page=min(3, len(examples)),
				label="Examples (from data/images/* if available)",
			)
	return demo


if __name__ == "__main__":
	# E.g. PORT=7860 MODEL_PATH=best.pt python app/inference_ui.py
	ui = build_interface()
	ui.launch(
		server_name=os.getenv("HOST", "127.0.0.1"),
		server_port=int(os.getenv("PORT", "7860")),
		show_error=True,
		share=True,
	)


