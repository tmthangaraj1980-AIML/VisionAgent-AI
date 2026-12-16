# VisionAgent AI

An AI-powered tool-calling agent that integrates computer
vision, structured web data extraction, human-in-the-loop
validation and COCO annotation export.

## Key Features

- LLM-based function calling using Groq API
- Object detection using pretrained YOLO11n
- Bounding box visualization and confidence scores
- Structured web data extraction using BeautifulSoup
- Human review: approve, edit or reject detections
- COCO-compatible JSON annotation export
- FastAPI REST API with Swagger documentation
- Custom HTML, CSS and JavaScript interface
- CPU-based inference without requiring a GPU
- Docker-based deployment configuration

## Architecture

```mermaid
flowchart TD
    A[User Interface] --> B[FastAPI Backend]
    B --> C[Groq LLM Agent]
    C --> D{Tool Selection}
    D --> E[YOLO Object Detection]
    D --> F[Web Data Extraction]
    E --> G[Human Review]
    G --> H[COCO JSON Export]
    F --> I[Structured JSON]
    H --> A
    I --> A
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| LLM | GPT-OSS-20B via Groq |
| Computer Vision | YOLO11n |
| Deep Learning | PyTorch CPU |
| Backend | FastAPI |
| Image Processing | OpenCV, Pillow |
| Web Extraction | Requests, BeautifulSoup |
| Frontend | HTML, CSS, JavaScript |
| Annotation Format | COCO JSON |
| Deployment | Docker, Uvicorn |
| Version Control | Git, GitHub |

## Project Structure

```text
VisionAgent_AI/
├── agent.py
├── tools.py
├── review.py
├── main.py
├── test_review.py
├── frontend/
│   └── index.html
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/tmthangaraj1980-AIML/VisionAgent-AI.git
cd VisionAgent-AI

python3.11 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Start the application:

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Application: http://127.0.0.1:8000

API Documentation: http://127.0.0.1:8000/docs

## Docker

```bash
docker build -t visionagent-ai .
docker run --env-file .env -p 8000:8000 visionagent-ai
```

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Application interface |
| GET | /api/health | Health check |
| POST | /api/upload | Image upload |
| POST | /api/agent | AI tool selection and execution |
| POST | /api/review | Human annotation review |
| POST | /api/export | COCO JSON export |

## Practical Applications

- AI-assisted image annotation
- Computer vision dataset preparation
- Human-in-the-loop quality assurance
- Structured information extraction
- AI workflow automation

## Security and Validation

- Environment-based API key management
- Maximum image upload size of 5 MB
- Image dimension validation
- Unique image identifiers
- Restricted website extraction
- HTTP redirects disabled
- Sensitive files excluded from Git and Docker

## Current Status

Working local prototype with demonstrated object detection,
LLM tool calling, human review and COCO JSON export.

The project uses a pretrained YOLO model without custom
training. Confidence scores are not equivalent to model
accuracy.

Docker deployment configuration is included but cloud
deployment has not yet been verified.

## Future Enhancements

- Segment Anything Model (SAM) integration
- CVAT integration
- Automated model evaluation using ground-truth annotations
- Batch image processing
- Rate limiting and automatic file cleanup
- User authentication and data isolation
- Structured execution logging

## Developer

**Thangaraj T**

M.E. Computer Science and Engineering
(Artificial Intelligence and Machine Learning) — Pursuing

- GitHub: https://github.com/tmthangaraj1980-AIML
- LinkedIn: https://www.linkedin.com/in/thangaraj-t-340169158/
- Portfolio: https://tmthangaraj1980-aiml.github.io/AI-ML-Portfolio/