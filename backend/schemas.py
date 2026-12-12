from typing import Dict, List, Optional
from pydantic import BaseModel


class UploadResponse(BaseModel):
    image_id: str
    modality: str
    width: int
    height: int


class PredictionResponse(BaseModel):
    image_id: str
    probabilities: Dict[str, float]
    flagged: List[str]
    abnormal_score: Optional[float] = None


class SegmentationResponse(BaseModel):
    image_id: str
    area_fraction: float
    boxes: List[List[float]]
    overlay_png_base64: str


class GradCAMResponse(BaseModel):
    image_id: str
    target_label: str
    region: dict
    overlay_png_base64: str


class ReportResponse(BaseModel):
    image_id: str
    report: dict
    text: str
    disclaimer: str
