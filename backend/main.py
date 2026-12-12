"""RadiaSense FastAPI backend.

Run:  uvicorn backend.main:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend import services
from backend.database import audit, init_db
from backend.schemas import (GradCAMResponse, PredictionResponse, ReportResponse,
                             SegmentationResponse, UploadResponse)
from backend.security import current_user
from src.config import CHEST_LABELS, DISCLAIMER
from src.report_generation.templates import build_report, report_to_text

MAX_UPLOAD_BYTES = 50 * 1024 * 1024

app = FastAPI(title="RadiaSense API", version="0.1.0",
              description="Educational/research prototype. " + DISCLAIMER)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:7860", "http://localhost:3000"],
                   allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def _startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "ok", "disclaimer": DISCLAIMER}


def _need_image(image_id: str):
    try:
        return services.load_and_preprocess(image_id)
    except FileNotFoundError:
        raise HTTPException(404, f"Unknown image_id {image_id}")
    except ValueError as e:
        raise HTTPException(422, str(e))


def _unavailable(e: Exception):
    return HTTPException(503, str(e))


@app.post("/images", response_model=UploadResponse)
async def upload_image(request: Request, file: UploadFile = File(...), modality: str = "chest_xray",
                       user: dict = Depends(current_user)):
    """1. Image upload API."""
    if modality not in {"chest_xray", "mri"}:
        raise HTTPException(422, "modality must be 'chest_xray' or 'mri'")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large")
    try:
        image_id = services.save_upload(data, file.filename or "upload.png")
        x, disp = services.load_and_preprocess(image_id)
    except ValueError as e:
        raise HTTPException(422, str(e))
    audit("upload", image_id, user["sub"], request.client.host if request.client else "")
    return UploadResponse(image_id=image_id, modality=modality, width=disp.shape[1], height=disp.shape[0])


@app.post("/images/{image_id}/preprocess")
def preprocess_endpoint(image_id: str):
    """2. Image preprocessing endpoint: returns the preprocessed preview (PNG, base64)."""
    x, disp = _need_image(image_id)
    return {"image_id": image_id, "shape": list(x.shape), "preview_png_base64": services.png_b64(disp)}


@app.post("/images/{image_id}/predict", response_model=PredictionResponse)
def predict(image_id: str, threshold: float = 0.5):
    """3. Prediction endpoint (multi-label)."""
    x, _ = _need_image(image_id)
    try:
        probs = services.get_classifier().predict(x)
    except services.ModelNotAvailable as e:
        raise _unavailable(e)
    flagged = [k for k, v in probs.items() if v >= threshold]
    return PredictionResponse(image_id=image_id, probabilities=probs, flagged=flagged,
                              abnormal_score=probs.get("abnormal"))


@app.post("/images/{image_id}/segment", response_model=SegmentationResponse)
def segment(image_id: str, score_threshold: float = 0.5):
    """4. Segmentation endpoint (Mask R-CNN)."""
    _, disp = _need_image(image_id)
    try:
        from src.segmentation.mask_rcnn import overlay_mask, segment as run_seg
        out = run_seg(services.get_segmenter(), disp, score_threshold)
    except services.ModelNotAvailable as e:
        raise _unavailable(e)
    mask = out["mask"]
    return SegmentationResponse(image_id=image_id, area_fraction=float(mask.mean()), boxes=out["boxes"],
                                overlay_png_base64=services.png_b64(overlay_mask(disp, mask)))


@app.post("/images/{image_id}/gradcam", response_model=GradCAMResponse)
def gradcam(image_id: str, label: str = ""):
    """5. Grad-CAM visualization endpoint."""
    import torch
    from src.classification.models import last_conv_layer
    from src.explainability.gradcam import GradCAM, overlay_heatmap, top_region

    x, disp = _need_image(image_id)
    try:
        clf = services.get_classifier()
    except services.ModelNotAvailable as e:
        raise _unavailable(e)
    names = ["abnormal"] if clf.task == "binary" else clf.labels
    if not label:
        label = max(clf.predict(x).items(), key=lambda kv: kv[1])[0]
    if label not in names:
        raise HTTPException(422, f"label must be one of {names}")
    cam_engine = GradCAM(clf.model, last_conv_layer(clf.model, clf.arch))
    try:
        t = torch.from_numpy(x).unsqueeze(0).to(clf.device).requires_grad_(True)
        cam = cam_engine(t, names.index(label))
    finally:
        cam_engine.remove()
    return GradCAMResponse(image_id=image_id, target_label=label, region=top_region(cam),
                           overlay_png_base64=services.png_b64(overlay_heatmap(disp, cam)))


@app.post("/images/{image_id}/report", response_model=ReportResponse)
def report(image_id: str, modality: str = "chest_xray", threshold: float = 0.5):
    """6. Report generation endpoint (structured report from model outputs)."""
    x, _ = _need_image(image_id)
    try:
        probs = services.get_classifier().predict(x)
    except services.ModelNotAvailable as e:
        raise _unavailable(e)
    rep = build_report(modality, probs, threshold)
    return ReportResponse(image_id=image_id, report=rep, text=report_to_text(rep), disclaimer=DISCLAIMER)
