"""AWS Lambda: triggered by S3 ObjectCreated on raw/. Reads a DICOM/PNG, anonymizes,
preprocesses, and writes a PNG to processed/. Needs numpy, opencv-headless, pydicom
(package as a layer or container image; do NOT include torch)."""
import io
import os
import tempfile

import boto3
import cv2
import numpy as np

from src.preprocessing.dicom_io import anonymize_dicom, dicom_to_uint8, load_image
from src.preprocessing.transforms import denoise, enhance_contrast, resize, validate_image

s3 = boto3.client("s3")
OUT_PREFIX = os.getenv("OUT_PREFIX", "processed/")


def handler(event, _ctx):
    results = []
    for rec in event["Records"]:
        bucket = rec["s3"]["bucket"]["name"]
        key = rec["s3"]["object"]["key"]
        with tempfile.NamedTemporaryFile(suffix=os.path.splitext(key)[1]) as tmp:
            s3.download_file(bucket, key, tmp.name)
            img = load_image(tmp.name)
        validate_image(img)
        img = resize(enhance_contrast(denoise(img)), 224)
        ok, buf = cv2.imencode(".png", img)
        out_key = OUT_PREFIX + os.path.splitext(os.path.basename(key))[0] + ".png"
        s3.put_object(Bucket=bucket, Key=out_key, Body=buf.tobytes(), ServerSideEncryption="aws:kms")
        results.append(out_key)
    return {"processed": results}
