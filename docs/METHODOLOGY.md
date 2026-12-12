# RadiaSense – Explainable Diagnostic Imaging Assistant for X-Ray & MRI

> **Educational and research prototype.** RadiaSense is not a replacement for professional medical diagnosis. It has **no regulatory approval** and **no clinical validation**.

## Contents
1. [Project Overview](#1-project-overview) · 2. [Industry Scenario](#2-industry-scenario) · 3. [Business Problem](#3-business-problem-statement) · 4. [Technology Stack](#4-technology-stack) · 5. [Datasets](#5-dataset-collection) · 6. [Preprocessing](#6-data-preprocessing) · 7. [Architecture](#7-proposed-system-architecture) · 8. [Methodology](#8-model-development-methodology) · 9. [Grad-CAM](#9-explainable-ai--grad-cam) · 10. [Report Generation](#10-medical-report-generation) · 11. [Evaluation](#11-model-evaluation) · 12. [Backend](#12-backend-development) · 13. [Frontend](#13-frontend-development) · 14. [Database & Storage](#14-database-and-storage) · 15. [Deployment](#15-deployment-methodology) · 16. [Security](#16-security-and-compliance) · 17. [Workflow](#17-complete-project-workflow) · 18. [Folder Structure](#18-project-folder-structure) · 19. [Timeline](#19-implementation-timeline) · 20. [Future Enhancements](#20-future-enhancements) · 21. [Expected Outcomes](#21-expected-outcomes)

---

## 1. Project Overview
RadiaSense analyzes chest X-ray images and MRI scans, identifies potential abnormalities, highlights affected regions, and generates structured radiology-style reports. It combines **Deep Learning**, **Computer Vision**, **Explainable AI** and **Natural Language Generation** to *assist* radiologists in image interpretation.

| Capability | Technique | Status |
|---|---|---|
| Normal vs abnormal screening | ResNet50 / VGG16 transfer learning | Implemented |
| Multi-label pathology classification (14 findings) | ResNet50 + sigmoid head | Implemented |
| Explainability heatmaps | Grad-CAM | Implemented |
| Region segmentation | Mask R-CNN | Implemented (needs mask-annotated data to train) |
| Structured report | Rule-based template + encoder-decoder (BioWordVec) | Template implemented; encoder-decoder implemented, training script provided |
| API + UI | FastAPI + Gradio | Implemented |
| Vision-Language / multi-agent / Gemini / zero-shot | — | **Proposed future enhancement only** |

## 2. Industry Scenario
**Medical imaging challenges.** Imaging volume has grown faster than the radiologist workforce. Each study requires careful comparison of subtle intensity patterns across many structures, and findings such as small nodules, early pneumothorax or subtle consolidation are easy to miss when reading under time pressure.

**Increasing workload.** A radiologist may read well over a hundred studies per shift. Fatigue, interruptions and backlog all raise the risk of perceptual and cognitive error.

**Manual interpretation.** Interpretation is a manual, subjective process: image review → mental comparison with prior studies → dictation or typing of a report → sign-off. Inter-reader variability is well documented.

**Delays in diagnosis and reporting.** Queues for non-urgent studies can stretch to days, and critical findings may sit unread behind routine cases. Report turnaround time directly affects treatment start.

**Importance of AI-assisted imaging.** AI can *triage* (surface likely-abnormal studies first), *pre-screen* (flag candidate findings), and *pre-draft* (produce a structured report for the radiologist to edit), while the radiologist keeps the final decision.

**Role of explainable AI.** Clinicians will not and should not trust an unexplained probability. Grad-CAM-style visualizations show *where* the model looked, so a radiologist can quickly confirm that the evidence is anatomically plausible or catch shortcut learning (e.g., a model keying on a chest tube, text marker or scanner artifact rather than lung tissue).

## 3. Business Problem Statement
A regional hospital network with **15 imaging centers** processes **2,000+ chest X-rays** and **500 MRI scans** per day (≈2,500 studies/day, roughly 165 per center on average).

RadiaSense must:
1. Automatically detect and localize abnormalities.
2. Perform multi-label disease classification.
3. Segment abnormal regions.
4. Generate structured clinical reports.
5. Provide explainable visualizations using Grad-CAM.
6. Integrate with existing radiology workflows (DICOM in, report out, human sign-off).

**Capacity note.** 2,500 studies/day is ≈1.7 studies/minute averaged over 24 h, or ≈5/minute over an 8-hour working day. A single GPU-enabled EC2 instance handles ResNet50 inference at that rate comfortably; horizontal scaling is needed mainly for burst load and redundancy.

## 4. Technology Stack
| Layer | Technology | Purpose in RadiaSense |
|---|---|---|
| Language | Python 3.10+ | All model, API and tooling code |
| Deep learning | PyTorch (TensorFlow is an acceptable alternative) | Training and inference; this repo uses PyTorch |
| Classification | ResNet50 / VGG16 | Pretrained CNN backbones for transfer learning |
| Segmentation | Mask R-CNN (torchvision) | Instance masks and boxes for abnormal regions |
| Explainable AI | Grad-CAM | Visual evidence for CNN predictions |
| Advanced models | Vision Transformer (ViT, via `timm`) | Alternative backbone explored in Week 3 |
| Medical NLP | BioWordVec (200-d fastText embeddings) | Biomedical word embeddings for the report decoder |
| Backend | FastAPI | REST API for upload, inference, reports |
| Frontend | Gradio (React is an alternative) | Upload, preview, results, report download |
| Database | PostgreSQL | Users, predictions, reports, metadata, audit log (SQLite for local dev) |
| Model storage | PyTorch `.pt` files / Joblib | Checkpoints and scikit-learn artifacts |
| Cloud | AWS EC2 (GPU), S3, Lambda | Inference host, DICOM/object storage, serverless preprocessing |
| Version control | Git + GitHub | Source control and CI |

## 5. Dataset Collection
> Figures below are approximate and taken from the public dataset descriptions; verify against each dataset's official page before citing them. Respect each dataset's license and data-use terms.

### 5.1 NIH ChestX-ray14
- **Description:** ≈112,000 frontal-view chest X-rays from ≈30,000 patients (NIH Clinical Center).
- **Format:** PNG, 1024×1024.
- **Labels:** 14 thoracic findings (Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural Thickening, Hernia) plus "No Finding". Labels were **text-mined from radiology reports**, so they are noisy.
- **Annotations:** `Data_Entry_2017.csv` (image, labels, patient ID, age, sex, view); a small subset has bounding boxes (`BBox_List_2017.csv`). **No pixel masks.**
- **Use here:** binary and multi-label classification, Grad-CAM, weakly supervised localization.

### 5.2 Brain Tumor MRI Dataset
- **Description:** ≈7,000 brain MRI slices (compiled from public sources).
- **Format:** JPG, varying sizes.
- **Labels:** 4 classes — glioma, meningioma, pituitary tumor, no tumor. Folder-per-class.
- **Use here:** MRI multi-class classification and Grad-CAM. (Class folders only; no masks.)

### 5.3 COVID-19 Radiography Database
- **Description:** ≈21,000 chest X-rays: COVID-19, Normal, Lung Opacity, Viral Pneumonia.
- **Format:** PNG, 299×299, with **lung masks** for the images.
- **Use here:** additional classification data; the lung masks support segmentation experiments (lung fields, not lesions).

### 5.4 Open-i Chest X-ray (Indiana University)
- **Description:** ≈7,500 chest X-rays paired with ≈3,900 radiology reports (NLM Open-i).
- **Format:** PNG images; reports as XML (Findings, Impression, MeSH tags).
- **Use here:** the **image–report pairs** for training/evaluating report generation (BLEU-4).

### 5.5 Organization on disk
```
data/
├── raw/
│   ├── nih_chestxray14/{images/, Data_Entry_2017.csv, BBox_List_2017.csv}
│   ├── brain_tumor_mri/{Training/, Testing/}/{glioma,meningioma,notumor,pituitary}/
│   ├── covid19_radiography/{COVID,Normal,Lung_Opacity,Viral Pneumonia}/{images,masks}/
│   └── openi/{images/, reports/*.xml}
├── processed/          # preprocessed PNGs (generated)
└── splits/             # train.csv / val.csv / test.csv (generated)
```

### 5.6 Train / validation / test split
**70 / 15 / 15, split by patient, not by image.** Multiple images of one patient are highly correlated; image-level splitting leaks near-duplicates into the test set and inflates metrics. `scripts/prepare_splits.py` implements this and `tests/test_preprocessing.py` verifies there is no patient overlap. NIH also publishes an official train/test list that should be used when comparing with published numbers.

### 5.7 DICOM handling
DICOM stores pixel data **and** metadata (patient identifiers, modality, windowing, rescale slope/intercept). `src/preprocessing/dicom_io.py`:
1. Reads pixels with `pydicom`.
2. Applies `RescaleSlope`/`RescaleIntercept`.
3. Applies window center/width (or min-max if absent).
4. Inverts `MONOCHROME1` images.
5. Scales to `uint8`.
6. `anonymize_dicom()` blanks patient-identifying tags and private tags before storage.

## 6. Data Preprocessing
Implemented in `src/preprocessing/transforms.py`; each step below maps to a function.

1. **Image loading** – `load_image()` handles PNG/JPG/DICOM → 2-D `uint8`.
2. **Missing/invalid data handling** – `validate_image()` rejects `None`, wrong dimensionality, tiny, NaN/Inf and blank (constant) images; `clean_dataframe()` drops missing paths and duplicates; missing labels are treated as "no finding" and should be counted and reported.
3. **Noise reduction** – median filter (salt-and-pepper), Gaussian, or non-local means.
4. **Contrast enhancement** – CLAHE (local contrast, bounded amplification).
5. **Resizing** – to 224×224 (`INTER_AREA`) for ResNet/VGG/ViT-B/16.
6. **Normalization** – scale to [0,1], replicate to 3 channels, apply ImageNet mean/std (the backbones are ImageNet-pretrained).
7. **Data augmentation (train only)** – small rotation (±10°), scale (±10%), translation (±5%), brightness/contrast jitter. **No horizontal flips for chest X-rays** (they relocate the heart and corrupt laterality).
8. **Label encoding** – `encode_multilabel("Effusion|Mass")` → multi-hot over the 14 classes; "No Finding" → all zeros; binary label = any positive; MRI uses integer class indices.
9. **Training/testing preparation** – patient-level split, `XRayDataset` + `DataLoader`, positive-class weighting for imbalance.

```python
from src.preprocessing.dicom_io import load_image
from src.preprocessing.transforms import preprocess

gray = load_image("sample.dcm")           # uint8 HxW
x, display = preprocess(gray, size=224)   # x: float32 3x224x224, display: uint8 224x224

from src.preprocessing.labels import encode_multilabel
from src.config import CHEST_LABELS
y = encode_multilabel("Effusion|Mass", CHEST_LABELS)   # 14-d multi-hot
```

## 7. Proposed System Architecture
Pipeline: **(1)** user uploads an X-ray or MRI → **(2)** FastAPI receives it → **(3)** preprocessing → **(4)** deep-learning model analyzes it → **(5)** abnormality classification → **(6)** segmentation of abnormal regions → **(7)** Grad-CAM heatmap → **(8)** report generation → **(9)** results displayed in the frontend.

```mermaid
flowchart LR
    U[User: radiologist / technician] -->|upload PNG/JPG/DICOM| FE[Frontend: Gradio / React]
    FE -->|HTTPS + JWT| API[FastAPI backend]
    API --> PRE[Preprocessing<br/>validate, denoise, CLAHE, resize, normalize]
    PRE --> CLS[Classification<br/>ResNet50 / ViT]
    PRE --> SEG[Segmentation<br/>Mask R-CNN]
    CLS --> CAM[Grad-CAM heatmap]
    CLS --> RPT[Report generation<br/>structured template + encoder-decoder]
    CAM --> RPT
    SEG --> RPT
    CLS --> RES[(Results)]
    CAM --> RES
    SEG --> RES
    RPT --> RES
    RES --> FE
    API <--> DB[(PostgreSQL<br/>users, predictions, reports, audit)]
    API <--> S3[(AWS S3<br/>DICOM / images / models)]
    L[AWS Lambda<br/>S3-triggered preprocessing] --> S3
    FE --> U
```

## 8. Model Development Methodology
> **Implemented vs proposed:** stages Basic → Advanced describe work that has code in this repo. The *State-of-the-Art Upgrades* are **proposals only and are not implemented**.

### Basic Level – Weeks 1–2 *(implemented)*
- Build a CNN with **ResNet50** (or VGG16) – `src/classification/models.py`.
- **Binary classification** (normal vs abnormal) – `train.py --task binary`.
- **Transfer learning:** stage 1 trains only the new head with the backbone frozen; stage 2 unfreezes all layers at 10× lower LR.
- Train on public datasets (NIH ChestX-ray14, COVID-19 Radiography, Brain Tumor MRI).
- **Target** 85–90 % validation accuracy. This is a *target*, not a promised result. Note that accuracy is misleading when classes are imbalanced; also track recall and ROC-AUC.

### Intermediate Level – Week 3 *(implemented)*
- **Multi-label classification** over 14 pathologies with sigmoid outputs + `BCEWithLogitsLoss` (+ `pos_weight`).
- Detect multiple co-occurring pathologies per image.
- **Grad-CAM** integration – `src/explainability/gradcam.py`.
- **Explore ViT** – `build_vit()` (timm). Grad-CAM as written is for CNNs; ViTs need attention rollout, which is listed as future work.
- Generate explainability heatmaps (overlay + "top region" description).

### Advanced Level – Weeks 4–5
- **Mask R-CNN** segmentation – `src/segmentation/mask_rcnn.py`, `train_maskrcnn.py` *(implemented; requires mask-annotated data — ChestX-ray14 has none, so use a mask-bearing dataset or weak box-derived masks and state this when reporting results)*.
- Identify and highlight abnormal regions (`overlay_mask`).
- **Encoder-decoder** architecture – CNN encoder + LSTM decoder – `src/report_generation/model.py` *(implemented)*.
- **BioWordVec** embeddings – `biowordvec.py` *(implemented; the embedding file must be downloaded separately; without it the code falls back to random embeddings and says so)*.
- **Automated clinical report generation** – template builder (implemented, used by the API) + learned decoder (`train_report.py`).
- **React or Gradio interface** – Gradio implemented in `frontend/app.py`.

### State-of-the-Art Upgrades *(PROPOSED — NOT IMPLEMENTED)*
| Upgrade | Idea |
|---|---|
| Multimodal multi-agent architecture | Specialist agents (X-ray, MRI, report, QA/critic) coordinated by an orchestrator |
| Vision-Language Models | Medical VLMs for image-grounded report drafting |
| Google Gemini 2.5 Flash integration *(if available)* | Optional API-based second opinion/report polish; would require a BAA/privacy review before any real patient data |
| Zero-shot learning | Detect unseen findings from text prompts (CLIP-style) |
| Attention-infused segmentation | Attention U-Net / transformer decoders; a starter `unet_attention.py` is included and marked **experimental** |
| Advanced explainable AI | Attention rollout for ViT, Grad-CAM++, Integrated Gradients, uncertainty estimates |

## 9. Explainable AI – Grad-CAM
**What it is.** Gradient-weighted Class Activation Mapping produces a coarse localization map showing which image regions most increased the score of a chosen class.

**Why it matters in healthcare.** It lets clinicians sanity-check predictions, helps developers detect shortcut learning, supports auditability and is a prerequisite for responsible deployment. *Caveat:* a plausible-looking heatmap is not proof that the prediction is correct, and heatmaps are low-resolution.

**How heatmaps are generated.**
1. Forward pass; capture feature maps **A^k** of the last convolutional layer (`layer4[-1]` for ResNet50).
2. Backpropagate the target class logit **y^c**; capture gradients ∂y^c/∂A^k.
3. Channel weights **α_k** = global average of the gradients over the spatial grid.
4. Heatmap **L = ReLU(Σ_k α_k · A^k)**, normalized to [0,1] and upsampled to the image size.

**How highlighting works.** The map is colorized (JET) and alpha-blended over the preprocessed image; warm colors mark regions that most increased the class score. `top_region()` converts the map to a coarse text location (e.g., "lower right image side") used in the report.

**How users see it.** The `/images/{id}/gradcam` endpoint returns a PNG overlay shown next to the original image in the UI; the user can choose the target finding.

```mermaid
flowchart LR
    A[Preprocessed image] --> B[CNN forward pass]
    B --> C[Last conv feature maps A_k]
    B --> D[Class score y_c]
    D -->|backprop| E[Gradients dy_c/dA_k]
    E --> F[Global-avg-pool -> weights a_k]
    C --> G[Weighted sum + ReLU]
    F --> G
    G --> H[Normalize + upsample]
    H --> I[Overlay heatmap on image]
    I --> J[Shown to the radiologist]
```

## 10. Medical Report Generation
1. **Image feature extraction** – ResNet50 trunk → 2048-d vector → 512-d projection.
2. **Encoder-decoder** – the image feature initializes the LSTM decoder's hidden state; the decoder emits report tokens (teacher forcing in training, greedy decoding at inference).
3. **BioWordVec embeddings** – 200-d biomedical embeddings initialize the decoder's embedding layer so rare clinical terms start with meaningful vectors.
4. **Workflow** – image → features → (a) classifier probabilities, (b) Grad-CAM region, (c) segmentation area → structured template (+ optional generated sentence) → report.
5. **Structured format** – Technique · Findings · Impression · Recommendation · Disclaimer.
6. **Evaluation** – corpus **BLEU-4** against the reference reports (`bleu.py`). BLEU measures n-gram overlap, not clinical correctness; also review clinically (e.g., CheXpert-label F1) when possible.

**Illustrative example — NOT an actual diagnosis**
```
RadiaSense AI-Assisted Preliminary Report            [ILLUSTRATIVE EXAMPLE ONLY]
Modality: chest_xray
TECHNIQUE:      Automated analysis of a single chest_xray image.
FINDINGS:       Model-flagged possible findings: Effusion (82%, high model
                confidence). Attention is concentrated in the lower right image
                side region.
IMPRESSION:     Possible effusion; clinical correlation advised.
RECOMMENDATION: Review by a qualified radiologist before any clinical use.
DISCLAIMER:     Educational/research prototype. No regulatory approval, no
                clinical validation. Not for diagnosis or treatment decisions.
```

## 11. Model Evaluation
| Metric | Definition | Why it matters here |
|---|---|---|
| **Accuracy** | (TP+TN) / all | Easy to read but misleading under class imbalance (most studies are normal) |
| **Precision** | TP / (TP+FP) | How many flagged findings are real; low precision → alert fatigue |
| **Recall (sensitivity)** | TP / (TP+FN) | How many true findings are caught; the key safety metric for screening |
| **F1-score** | 2PR / (P+R) | Balance of precision and recall |
| **Confusion matrix** | Counts of TN, FP, FN, TP | Shows *what kind* of errors occur |
| **ROC-AUC** | Area under TPR-vs-FPR curve | Threshold-independent ranking quality; report per class for multi-label |
| **Dice Similarity Coefficient** | 2\|A∩B\| / (\|A\|+\|B\|) | Overlap between predicted and reference masks |
| **BLEU-4** | Geometric mean of 1–4-gram precision × brevity penalty | Text overlap of generated vs reference reports |

**Project targets (targets, not guaranteed results):**
- Binary classification validation accuracy: **85–90 %**.
- **BLEU-4 > 0.41.**
- **Dice similarity coefficient > 95 %** for segmentation.

These are goals to aim for. Actual results depend on data quality, label noise, split strategy and compute, and must be measured and reported honestly on a held-out **test** set (not the validation set used for model selection). The Dice > 95 % goal is very ambitious for small, ill-defined lesions (it is more realistic for large structures such as lung fields); if it is not met, report the measured value and discuss why. NIH labels are text-mined and noisy, which caps attainable metrics.

Implementation: `src/classification/evaluate.py`, `src/segmentation/metrics.py`, `src/report_generation/bleu.py` (all covered by `tests/test_metrics.py`).

## 12. Backend Development
FastAPI app in `backend/main.py` (interactive docs at `/docs`).

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness + disclaimer |
| `/images` | POST (multipart) | **Image upload** – validates type/size, stores file, returns `image_id` |
| `/images/{id}/preprocess` | POST | **Preprocessing** – returns the preprocessed preview |
| `/images/{id}/predict` | POST | **Prediction** – per-label probabilities + flagged labels |
| `/images/{id}/segment` | POST | **Segmentation** – mask overlay, boxes, area fraction |
| `/images/{id}/gradcam` | POST | **Grad-CAM** – heatmap overlay for a chosen/top label |
| `/images/{id}/report` | POST | **Report generation** – structured report + text |

**Response handling.** Pydantic schemas (`backend/schemas.py`) validate every response; images are returned as base64 PNG. Errors use proper HTTP codes: `404` unknown image, `413` file too large, `422` invalid input/image, `503` model checkpoint not available (the API never fabricates predictions when a model is missing).

```bash
curl -F "file=@chest.png" "http://localhost:8000/images?modality=chest_xray"
# {"image_id":"a1b2c3d4e5f6","modality":"chest_xray","width":224,"height":224}
curl -X POST "http://localhost:8000/images/a1b2c3d4e5f6/predict?threshold=0.5"
# {"image_id":"...","probabilities":{"Effusion":0.82,...},"flagged":["Effusion"],"abnormal_score":null}
```

## 13. Frontend Development
Gradio app in `frontend/app.py` (`python frontend/app.py`, port 7860). A React client can call the same REST API.

| Page / element | Implementation |
|---|---|
| Home | Title, scope statement and disclaimer banner |
| Image upload | File picker (PNG/JPG/DICOM) + modality selector |
| Image preview | Preprocessed image returned by `/preprocess` |
| Prediction results | Table of findings sorted by probability |
| Abnormality detection | Rows above threshold marked `FLAGGED` |
| Segmentation visualization | Mask overlay (shows a warning if no segmentation model is loaded) |
| Grad-CAM heatmap | Overlay for the top predicted finding |
| Generated report | Text box with the structured report |
| Result download | Report downloadable as a `.txt` file |

## 14. Database and Storage
| Data | Where | Notes |
|---|---|---|
| Images (DICOM/PNG) | **AWS S3** (local folder in dev) | SSE-KMS encryption, private bucket, lifecycle rules; DB stores only the URI |
| Predictions | PostgreSQL `predictions` | Probabilities as JSON + model version |
| Reports | PostgreSQL `reports` | Structured JSON + rendered text |
| User information | PostgreSQL `users` | bcrypt password hash, role; no patient identifiers |
| Model metadata | PostgreSQL `model_metadata` | Name, version, artifact URI, evaluation metrics, training date |
| Audit log | PostgreSQL `audit_log` | Who did what to which resource, when, from where |
| Secure access | JWT + role-based access (`backend/security.py`), IAM least-privilege roles, TLS in transit | |

Schema: `backend/database.py` (SQLAlchemy; SQLite fallback for local development).

## 15. Deployment Methodology
**Local development**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare_splits.py --csv data/raw/nih_chestxray14/Data_Entry_2017.csv --images data/raw/nih_chestxray14/images
python -m src.classification.train --task multilabel --csv data/splits/train.csv --val-csv data/splits/val.csv
uvicorn backend.main:app --reload          # terminal 1
python frontend/app.py                     # terminal 2
```

**Cloud workflow**
1. **Model training** – on a GPU machine (Colab/SageMaker/EC2 GPU).
2. **Model saving** – `torch.save` to `models/*.pt`; upload artifacts to S3 (`aws s3 cp models/ s3://<bucket>/models/ --recursive`); record version + metrics in `model_metadata`.
3. **FastAPI deployment** – Docker image (`deployment/Dockerfile`), run on a **GPU-enabled EC2** instance (e.g., `g4dn.xlarge`) with the NVIDIA container toolkit; `docker compose -f deployment/docker-compose.yml up` brings up API + PostgreSQL + frontend.
4. **Frontend deployment** – Gradio container (or React build on S3 + CloudFront) behind an HTTPS load balancer.
5. **S3 for DICOM storage** – raw uploads to `raw/`, encrypted and private.
6. **Lambda for preprocessing** – `deployment/aws/lambda_preprocess.py`, triggered by S3 `ObjectCreated` on `raw/`; anonymizes + preprocesses and writes to `processed/`.
7. **Model inference integration** – API loads the checkpoint at first request (or from S3 at startup) and serves `/predict`, `/gradcam`, `/segment`, `/report`.

Never put patient data in a public bucket, a git repo or logs. Deploying with real patient data requires the compliance steps in §16.

## 16. Security and Compliance
- **Patient data privacy** – minimize collected data; de-identify DICOM (`anonymize_dicom`); never log pixel data or identifiers; use synthetic/public data for development.
- **HIPAA considerations** – any deployment handling PHI needs a Business Associate Agreement with the cloud provider, HIPAA-eligible services only, access controls, audit trails, breach procedures and a risk assessment. *This repository does not make a deployment HIPAA-compliant by itself.*
- **Secure image storage** – private S3, SSE-KMS, bucket policies, versioning, retention rules.
- **Authentication and authorization** – JWT bearer tokens, role checks (`radiologist`, `admin`, `viewer`); `AUTH_ENABLED=false` is for local development only and `JWT_SECRET` must come from a secrets manager.
- **Encryption** – TLS 1.2+ in transit; KMS encryption at rest for S3 and RDS/PostgreSQL volumes.
- **Audit logging** – uploads and result access recorded in `audit_log`.
- **Explainability** – Grad-CAM overlays accompany predictions so reviewers can inspect evidence.
- **Responsible AI** – human-in-the-loop sign-off, subgroup performance checks (age, sex, scanner, site), bias and drift monitoring, versioned models, clear disclosure that output is AI-generated.
- **Limitations of automated analysis** – label noise in public datasets; domain shift between hospitals/scanners; poor calibration; heatmaps are coarse and can mislead; rare findings are under-represented; reports can omit or hallucinate details; single-image analysis ignores clinical history and prior studies.

**Regulatory status:** RadiaSense has **no regulatory approval** (e.g., FDA clearance, CE marking) and **no clinical validation**. Do not use it for diagnosis or treatment decisions.

## 17. Complete Project Workflow
```mermaid
flowchart TD
    A[Dataset Collection] --> B[Data Preprocessing]
    B --> C[Model Training]
    C --> D[Model Evaluation]
    D --> E[Abnormality Detection]
    E --> F[Image Segmentation]
    F --> G[Grad-CAM Explainability]
    G --> H[Report Generation]
    H --> I[FastAPI Integration]
    I --> J[Frontend Integration]
    J --> K[Deployment]
    D -.targets not met.-> C
```

## 18. Project Folder Structure
```
RadiaSense/
├── data/                      # raw/, processed/, splits/ (git-ignored contents)
├── notebooks/                 # exploration & quick-start notebook
├── models/                    # saved checkpoints (git-ignored)
├── src/
│   ├── config.py
│   ├── preprocessing/         # dicom_io, transforms, labels, dataset
│   ├── classification/        # models, train, evaluate, inference
│   ├── segmentation/          # mask_rcnn, train_maskrcnn, metrics, unet_attention (experimental)
│   ├── explainability/        # gradcam
│   └── report_generation/     # vocab, biowordvec, model, train_report, templates, bleu
├── backend/                   # FastAPI app, schemas, services, database, security
├── frontend/                  # Gradio app
├── deployment/                # Dockerfile, docker-compose, AWS Lambda
├── scripts/                   # prepare_splits.py
├── tests/
├── docs/                      # METHODOLOGY.md
├── .github/workflows/ci.yml
├── requirements.txt
├── .gitignore
└── README.md
```

## 19. Implementation Timeline (6 weeks)
| Week | Focus | Deliverables |
|---|---|---|
| 1 | Dataset collection & preprocessing | Datasets downloaded, DICOM handling, preprocessing pipeline, patient-level splits |
| 2 | CNN & binary classification | ResNet50 transfer learning, normal-vs-abnormal model, baseline metrics |
| 3 | Multi-label classification & Grad-CAM | 14-label model, per-class AUC, Grad-CAM overlays, ViT experiment |
| 4 | Segmentation & report generation | Mask R-CNN, Dice evaluation, BioWordVec encoder-decoder, BLEU-4 |
| 5 | FastAPI & frontend | All endpoints, Gradio UI, database integration |
| 6 | Testing, integration, documentation, deployment | Unit/integration tests, Docker, AWS deployment, final report |

## 20. Future Enhancements
- **Advanced Vision-Language Models** – image-grounded report drafting.
- **Multi-agent medical AI** – specialist and reviewer agents with an orchestrator.
- **Improved segmentation** – attention/transformer-based networks, 3-D MRI volumes.
- **Multimodal learning** – combine images with clinical notes, labs and prior studies.
- **Real-time inference** – TensorRT/ONNX, batching, model quantization.
- **Hospital information-system integration** – DICOMweb, HL7/FHIR, PACS/RIS connectors.
- **Improved report generation** – transformer decoders, clinical-entity-aware evaluation.

All of the above are **proposals, not implemented features.**

## 21. Expected Outcomes
- **Project outcomes:** a working end-to-end prototype — upload, preprocessing, classification, Grad-CAM, segmentation (given mask data), report generation, API and UI.
- **Technical contributions:** reproducible patient-level splitting; transfer-learning pipeline with imbalance handling; Grad-CAM integration; modular segmentation and report modules; tested metrics; containerized deployment.
- **Business benefits (potential):** faster triage of likely-abnormal studies, more consistent report structure, reduced drafting time, and an explainable second look — *to be demonstrated through proper evaluation, not assumed*.
- **Limitations:** results depend on noisy public labels; no clinical validation; segmentation needs mask-annotated data; targets (BLEU-4 > 0.41, Dice > 95 %, 85–90 % accuracy) may not be reached; not approved for clinical use.
- **Research possibilities:** robust cross-hospital generalization, calibration and uncertainty estimation, weakly supervised localization, faithful explanations beyond Grad-CAM, clinically grounded report-evaluation metrics, fairness analysis.
