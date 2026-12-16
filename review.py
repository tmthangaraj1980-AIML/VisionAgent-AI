import json
from pathlib import Path
from PIL import Image


def review_detection(detection, action, corrected_label=None):
    if action not in {"approve", "edit", "reject"}:
        raise ValueError("Invalid review action")

    reviewed = detection.copy()
    reviewed["review_status"] = action

    if action == "edit":
        if not corrected_label or not corrected_label.strip():
            raise ValueError("Corrected label is required")

        reviewed["label"] = corrected_label.strip()

    return reviewed


def export_coco(image_path, detections):

    with Image.open(image_path) as image:
        width, height = image.size

    coco = {
        "images": [{
            "id": 1,
            "file_name": Path(image_path).name,
            "width": width,
            "height": height
        }],
        "annotations": [],
        "categories": []
    }

    categories = {}

    for detection in detections:

        if detection.get("review_status") not in {
            "approve", "edit"
        }:
            continue

        label = detection["label"]

        if label not in categories:
            categories[label] = len(categories) + 1

        x1, y1, x2, y2 = detection["bbox"]

        w = x2 - x1
        h = y2 - y1

        coco["annotations"].append({
            "id": len(coco["annotations"]) + 1,
            "image_id": 1,
            "category_id": categories[label],
            "bbox": [x1, y1, w, h],
            "area": w * h,
            "iscrowd": 0
        })

    coco["categories"] = [
        {"id": category_id, "name": label}
        for label, category_id in categories.items()
    ]

    

    return coco