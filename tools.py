from pathlib import Path
from functools import lru_cache
import requests
from bs4 import BeautifulSoup
from ultralytics import YOLO
from pydantic import BaseModel


class Detection(BaseModel):
    label: str
    confidence: float
    bbox: list[float]


@lru_cache(maxsize=1)
def load_model():
    return YOLO("yolo11n.pt")


def detect_objects(image_path: str):
    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError("Image not found")

    model = load_model()

    result = model.predict(
        source=str(path),
        device="cpu",
        conf=0.25,
        verbose=False
    )[0]

    detections = []

    for box in result.boxes:
        detection = Detection(
            label=result.names[int(box.cls.item())],
            confidence=round(float(box.conf.item()), 3),
            bbox=box.xyxy[0].tolist()
        )

        detections.append(detection.model_dump())

    output_path = Path("outputs") / f"detected_{path.name}"
    result.save(filename=str(output_path))

    return {
        "status": "success",
        "total_objects": len(detections),
        "detections": detections,
        "output_image": str(output_path)
    }


def extract_web_data(url: str):

    # Restrict network access during prototype testing.
    if url.rstrip("/") != "https://example.com":
        raise ValueError("Only example.com is allowed in this demo")

    response = requests.get(
        url,
        timeout=10,
        allow_redirects=False
    )

    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    return {
        "status": "success",
        "url": url,
        "title": soup.title.get_text(strip=True) if soup.title else "",
        "headings": [
            tag.get_text(strip=True)
            for tag in soup.find_all(["h1", "h2", "h3"])
        ],
        "paragraphs": [
            tag.get_text(strip=True)
            for tag in soup.find_all("p")
        ]
    }