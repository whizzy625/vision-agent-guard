from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from pipeline import VisionAgentGuardPipeline

app = FastAPI(
    title="vision-agent-guard API",
    description="面向复杂场景的多模态视觉感知与 Agent 异常处置系统",
    version="1.0.0",
)

_pipeline: VisionAgentGuardPipeline | None = None


def get_pipeline() -> VisionAgentGuardPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = VisionAgentGuardPipeline()
    return _pipeline


@app.get("/health")
def health() -> Dict[str, Any]:
    pipe = get_pipeline()
    return {
        "status": "ok",
        "mode": "mock" if pipe.mock_mode else "real",
        "gallery_size": pipe.recognizer.gallery_size,
        "sop_clauses": len(pipe.retriever.chunks),
    }


@app.post("/api/v1/analyze")
async def analyze(
    image: UploadFile = File(...),
    zone_id: str = Form("exhibition_hall"),
    non_working_hours: bool = Form(False),
) -> Dict[str, Any]:
    suffix = Path(image.filename or "upload.jpg").suffix or ".jpg"
    if suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        raise HTTPException(status_code=400, detail=f"Unsupported image format: {suffix}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(image.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        pipe = get_pipeline()
        result = pipe.analyze_image(tmp_path, zone_id=zone_id, non_working_hours=non_working_hours)
        payload = result.to_dict()
        # Preserve original uploaded filename for readability
        payload["image_path"] = image.filename or tmp_path.name
        return payload
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/v1/work-orders")
def list_work_orders(limit: int = 50) -> Dict[str, Any]:
    return {"work_orders": get_pipeline().toolbox.list_work_orders(limit=limit)}


@app.get("/api/v1/alerts")
def list_alerts(limit: int = 50) -> Dict[str, Any]:
    return {"alerts": get_pipeline().toolbox.list_alerts(limit=limit)}
