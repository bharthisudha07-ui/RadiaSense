# RadiaSense – Explainable Diagnostic Imaging Assistant for X-Ray & MRI

AI-assisted analysis of chest X-rays and MRI scans: abnormality classification, region segmentation, **Grad-CAM** explainability and structured radiology-style reports, served through **FastAPI** with a **Gradio** UI.

> ⚠️ **Educational and research prototype.** Not a replacement for professional medical diagnosis. No regulatory approval, no clinical validation. Do not use for diagnosis or treatment decisions.

📄 Full project documentation (all 21 sections, diagrams, targets): **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)**

## What is implemented vs proposed
| Feature | Status |
|---|---|
| DICOM/PNG/JPG loading, anonymization, preprocessing, augmentation, label encoding, patient-level split | ✅ Implemented + unit-tested |
| Binary & multi-label classification (ResNet50 / VGG16 / ViT), transfer learning | ✅ Implemented (needs your data + GPU to train) |
| Grad-CAM | ✅ Implemented (CNNs) |
| Mask R-CNN segmentation | ✅ Implemented (needs mask-annotated data) |
| Structured report (template) + encoder-decoder with BioWordVec | ✅ Implemented (BioWordVec file downloaded separately) |
| Metrics: accuracy, precision, recall, F1, confusion matrix, ROC-AUC, Dice, BLEU-4 | ✅ Implemented + unit-tested |
| FastAPI backend, Gradio frontend, PostgreSQL schema, JWT auth | ✅ Implemented |
| Docker, docker-compose, AWS Lambda preprocessing | ✅ Provided |
| Multi-agent architecture, VLMs, Gemini 2.5 Flash, zero-shot, attention segmentation (experimental stub only), advanced XAI | 🔭 **Proposed future work** |

**Project targets (not guaranteed results):** 85–90 % validation accuracy (binary), BLEU-4 > 0.41, Dice > 95 %.

## Quick start
```bash
git clone <your-repo-url> && cd RadiaSense
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Get datasets (see data/README.md), then build splits
python scripts/prepare_splits.py --csv data/raw/nih_chestxray14/Data_Entry_2017.csv \
                                 --images data/raw/nih_chestxray14/images
# 2) Train
python -m src.classification.train --task binary     --csv data/splits/train.csv --val-csv data/splits/val.csv
python -m src.classification.train --task multilabel --csv data/splits/train.csv --val-csv data/splits/val.csv
# 3) Serve
uvicorn backend.main:app --reload     # http://localhost:8000/docs
python frontend/app.py                # http://localhost:7860
```
Without trained checkpoints in `models/`, prediction endpoints return HTTP 503 rather than fake output.

## Tests
```bash
pip install pytest
pytest -q
```

## Docker
```bash
export POSTGRES_PASSWORD=change-me JWT_SECRET=$(openssl rand -hex 32)
docker compose -f deployment/docker-compose.yml up --build
```

## Repository layout
See [docs/METHODOLOGY.md §18](docs/METHODOLOGY.md#18-project-folder-structure).

## Data & privacy
Never commit patient data or model weights. `.gitignore` already excludes `data/raw`, DICOM/NIfTI files and `*.pt`. Check each dataset's license before use.

## License
Add a license of your choice (e.g., MIT) before publishing.
