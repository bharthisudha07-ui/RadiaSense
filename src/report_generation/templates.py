"""Structured report builder (rule-based, IMPLEMENTED in the core pipeline).

Turns model outputs (probabilities, Grad-CAM location, segmentation area) into a
structured radiology-style report. A learned encoder-decoder (model.py) can
supply the free-text FINDINGS sentence; this template guarantees a consistent,
auditable structure either way.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, Optional

from src.config import DISCLAIMER


def _confidence_phrase(p: float) -> str:
    if p >= 0.8:
        return "high model confidence"
    if p >= 0.5:
        return "moderate model confidence"
    return "low model confidence"


def build_report(modality: str, probs: Dict[str, float], threshold: float = 0.5,
                 cam_region: Optional[dict] = None, seg_area_fraction: Optional[float] = None,
                 generated_text: Optional[str] = None) -> Dict:
    flagged = {k: v for k, v in probs.items() if v >= threshold}
    top = sorted(flagged.items(), key=lambda kv: -kv[1])

    if not top:
        findings = "No abnormality exceeded the model's decision threshold."
        impression = "No model-flagged abnormality. Radiologist review is still required."
    else:
        parts = [f"{name.replace('_', ' ')} ({p:.0%}, {_confidence_phrase(p)})" for name, p in top]
        findings = "Model-flagged possible findings: " + "; ".join(parts) + "."
        if cam_region and cam_region.get("area_fraction", 0) > 0:
            findings += f" Attention is concentrated in the {cam_region['location']} region."
        if seg_area_fraction is not None:
            findings += f" Segmented region covers about {seg_area_fraction:.1%} of the image."
        impression = f"Possible {', '.join(n.replace('_', ' ').lower() for n, _ in top[:3])}; clinical correlation advised."

    if generated_text:
        findings += f" Generated description: {generated_text}"

    return {
        "title": "RadiaSense AI-Assisted Preliminary Report",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modality": modality,
        "technique": f"Automated analysis of a single {modality} image.",
        "findings": findings,
        "impression": impression,
        "recommendation": "Review by a qualified radiologist before any clinical use.",
        "disclaimer": DISCLAIMER,
    }


def report_to_text(r: Dict) -> str:
    return (
        f"{r['title']}\nGenerated (UTC): {r['generated_at']}\nModality: {r['modality']}\n\n"
        f"TECHNIQUE:\n{r['technique']}\n\nFINDINGS:\n{r['findings']}\n\n"
        f"IMPRESSION:\n{r['impression']}\n\nRECOMMENDATION:\n{r['recommendation']}\n\n"
        f"DISCLAIMER:\n{r['disclaimer']}\n"
    )
