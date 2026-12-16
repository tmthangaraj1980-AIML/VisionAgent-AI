from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image

from agent import select_tool
from tools import detect_objects, extract_web_data
from review import review_detection, export_coco
from fastapi.responses import FileResponse

app = FastAPI(title="VisionAgent AI", version="1.0")

Path("uploads").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")


class AgentRequest(BaseModel):
    request: str
    image_id: str | None = None


class ReviewRequest(BaseModel):
    detection: dict
    action: str
    corrected_label: str | None = None


class ExportRequest(BaseModel):
    image_id: str
    detections: list[dict]


def get_image_path(image_id):
    path = Path("uploads") / f"{image_id}.jpg"

    if not image_id.isalnum() or not path.is_file():
        raise HTTPException(400, "Invalid image ID")

    return str(path)


@app.get("/")
def home():
    return FileResponse("frontend/index.html")


@app.get("/api/health")
def health():
    return {"status": "healthy"}


@app.post("/api/upload")
def upload_image(file: UploadFile = File(...)):
    content = file.file.read(5 * 1024 * 1024 + 1)

    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(400, "Maximum image size is 5 MB")

    from io import BytesIO

    image_id = uuid4().hex
    path = Path("uploads") / f"{image_id}.jpg"

    try:
        with Image.open(BytesIO(content)) as image:
            if image.width * image.height > 16000000:
                raise ValueError("Image dimensions too large")

            image.convert("RGB").save(path)

    except Exception:
        raise HTTPException(400, "Invalid or oversized image")

    return {"image_id": image_id}


@app.post("/api/agent")
def run_agent(data: AgentRequest):

    request = data.request

    if data.image_id:
        image_path = get_image_path(data.image_id)

        request += (
            f"\nAn image has already been uploaded."
            f"\nAvailable image path: {image_path}"
            "\nUse detect_objects if object detection is requested."
        )

    selected = select_tool(request)
    tool = selected.get("tool")

    try:
        if tool == "detect_objects":
            if not data.image_id:
                raise HTTPException(400, "Upload an image first")

            result = detect_objects(get_image_path(data.image_id))

        elif tool == "extract_web_data":
            result = extract_web_data(
                selected["arguments"]["url"]
            )

        else:
            return selected

        return {
            "selected_tool": tool,
            "result": result
        }

    except ValueError as error:
        raise HTTPException(400, str(error))


@app.post("/api/review")
def review(data: ReviewRequest):
    try:
        return review_detection(
            data.detection,
            data.action,
            data.corrected_label
        )
    except ValueError as error:
        raise HTTPException(400, str(error))


@app.post("/api/export")
def export(data: ExportRequest):
    return export_coco(
        get_image_path(data.image_id),
        data.detections
    )