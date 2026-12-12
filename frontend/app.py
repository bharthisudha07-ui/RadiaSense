"""Gradio frontend.

Run:  python frontend/app.py   (backend must be running at RADIASENSE_API)
Pages/tabs: Home, Upload & Preview, Results (prediction, abnormalities, segmentation,
Grad-CAM), Report (view + download).
"""
from __future__ import annotations

import base64
import io
import os
import tempfile

import gradio as gr
import numpy as np
import requests
from PIL import Image

API = os.getenv("RADIASENSE_API", "http://localhost:8000")
DISCLAIMER = ("Educational/research prototype. Not clinically validated, not approved for "
              "diagnosis. Always have a qualified radiologist review results.")


def _img(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def _post(path, **kw):
    r = requests.post(f"{API}{path}", timeout=120, **kw)
    if r.status_code != 200:
        raise gr.Error(f"{r.status_code}: {r.json().get('detail', r.text)}")
    return r.json()


def upload(file, modality):
    if file is None:
        raise gr.Error("Please choose an image first.")
    with open(file, "rb") as f:
        up = _post("/images", files={"file": (os.path.basename(file), f)}, params={"modality": modality})
    prev = _post(f"/images/{up['image_id']}/preprocess")
    return up["image_id"], _img(prev["preview_png_base64"])


def analyze(image_id, modality):
    if not image_id:
        raise gr.Error("Upload an image first.")
    pred = _post(f"/images/{image_id}/predict")
    table = [[k, round(v, 3), "FLAGGED" if k in pred["flagged"] else ""]
             for k, v in sorted(pred["probabilities"].items(), key=lambda kv: -kv[1])]
    cam = _post(f"/images/{image_id}/gradcam")
    try:
        seg = _post(f"/images/{image_id}/segment")
        seg_img = _img(seg["overlay_png_base64"])
    except gr.Error as e:
        gr.Warning(f"Segmentation unavailable: {e}")
        seg_img = None
    rep = _post(f"/images/{image_id}/report", params={"modality": modality})
    path = os.path.join(tempfile.gettempdir(), f"radiasense_report_{image_id}.txt")
    with open(path, "w") as f:
        f.write(rep["text"])
    return table, seg_img, _img(cam["overlay_png_base64"]), rep["text"], path


with gr.Blocks(title="RadiaSense") as demo:
    gr.Markdown("# RadiaSense\nExplainable diagnostic imaging assistant for chest X-ray & MRI")
    gr.Markdown(f"**{DISCLAIMER}**")
    image_id = gr.State("")
    with gr.Row():
        with gr.Column():
            file = gr.File(label="Upload X-ray / MRI (PNG, JPG, DICOM)", type="filepath")
            modality = gr.Radio(["chest_xray", "mri"], value="chest_xray", label="Modality")
            up_btn = gr.Button("Upload & preview")
            preview = gr.Image(label="Preprocessed preview")
            run_btn = gr.Button("Analyze", variant="primary")
        with gr.Column():
            table = gr.Dataframe(headers=["Finding", "Probability", "Flag"], label="Prediction / abnormality detection")
            with gr.Row():
                seg_out = gr.Image(label="Segmentation")
                cam_out = gr.Image(label="Grad-CAM heatmap")
            report_box = gr.Textbox(label="Generated report", lines=14)
            download = gr.File(label="Download report")
    up_btn.click(upload, [file, modality], [image_id, preview])
    run_btn.click(analyze, [image_id, modality], [table, seg_out, cam_out, report_box, download])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
