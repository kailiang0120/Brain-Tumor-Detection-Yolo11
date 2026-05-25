import argparse
import json
import mimetypes
import sys
import urllib.request
import uuid
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test the Brain Tumor Detection API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:7860", help="API base URL")
    parser.add_argument("--image", help="Optional image path to submit to /predict")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    with urllib.request.urlopen(f"{base_url}/health", timeout=30) as response:
        health_payload = json.loads(response.read().decode("utf-8"))
    print("Health:", health_payload)

    if args.image:
        image_path = Path(args.image)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        boundary = f"----brain-tumor-api-{uuid.uuid4().hex}"
        mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
        image_bytes = image_path.read_bytes()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="return_image"\r\n\r\n'
            f"false\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{image_path.name}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode("utf-8") + image_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        request = urllib.request.Request(
            f"{base_url}/predict",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            predict_payload = json.loads(response.read().decode("utf-8"))
        print("Predict:", predict_payload)

    return 0


if __name__ == "__main__":
    sys.exit(main())
