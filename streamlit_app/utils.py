import requests
from PIL import Image, ImageDraw, ImageFont

COLORS = [
    "#FF3838", "#FF9D97", "#FF701F", "#FFB21D", "#CFD231",
    "#48F90A", "#92CC17", "#3DDB86", "#1A9334", "#00D4BB",
    "#2C99A8", "#00C2FF", "#344593", "#6473FF", "#0018EC",
    "#8438FF", "#520085", "#CB38FF", "#FF95C8", "#FF37C7",
]


def call_predict_api(base_url: str, image_bytes: bytes, filename: str = "image.jpg") -> dict:
    """Send a single image to /predict."""
    try:
        resp = requests.post(
            f"{base_url}/predict",
            files={"image": (filename, image_bytes, "image/jpeg")},
            timeout=60,
        )
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"error": "ConnectionError", "message": "Cannot connect to inference API"}
    except requests.exceptions.Timeout:
        return {"error": "Timeout", "message": "Request timed out"}
    except Exception as e:
        return {"error": "Error", "message": str(e)}


def call_batch_predict_api(base_url: str, images: list[tuple[str, bytes]]) -> dict:
    """Send multiple images to /predict/batch."""
    try:
        files = [("images", (name, data, "image/jpeg")) for name, data in images]
        resp = requests.post(f"{base_url}/predict/batch", files=files, timeout=120)
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"error": "ConnectionError", "message": "Cannot connect to inference API"}
    except requests.exceptions.Timeout:
        return {"error": "Timeout", "message": "Request timed out"}
    except Exception as e:
        return {"error": "Error", "message": str(e)}


def check_health(base_url: str) -> dict | None:
    try:
        resp = requests.get(f"{base_url}/health", timeout=5)
        return resp.json()
    except Exception:
        return None


def fetch_metrics(base_url: str) -> str | None:
    try:
        resp = requests.get(f"{base_url}/metrics", timeout=5)
        return resp.text
    except Exception:
        return None


def draw_bboxes(image: Image.Image, detections: list[dict]) -> Image.Image:
    """Draw bounding boxes with labels on a PIL Image."""
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except (IOError, OSError):
        font = ImageFont.load_default()
        font_small = font

    for det in detections:
        bbox = det["bbox"]
        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
        class_id = det.get("class_id", 0)
        color = COLORS[class_id % len(COLORS)]
        label = f"{det['class_name']} {det['confidence']:.0%}"

        for offset in range(3):
            draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline=color)

        text_bbox = draw.textbbox((x1, y1), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        padding = 6
        draw.rectangle(
            [x1, y1 - text_h - padding * 2, x1 + text_w + padding * 2, y1],
            fill=color,
        )
        draw.text((x1 + padding, y1 - text_h - padding), label, fill="white", font=font)

    return image
