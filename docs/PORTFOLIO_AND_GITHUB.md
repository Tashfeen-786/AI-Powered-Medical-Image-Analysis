# GitHub Repository & Portfolio Materials

**Developed by Mohammad Tashfeen**

> **Publication Note:** This local repository is GitHub-ready. It has **not** been pushed to a live GitHub URL because no GitHub account credentials were connected in this environment.

## Suggested Repository Name
`ai-powered-medical-image-analysis`

## GitHub Repository Description
End-to-end AI medical image analysis web app (Normal vs Pneumonia chest X-rays) featuring Kermany CC BY 4.0 leakage audit, Custom CNN vs MobileNetV2 comparison (0.9599 test ROC-AUC), Grad-CAM explainability, Flask REST API, Guest Mode, and automated Playwright/pytest QA.

## Suggested Repository Topics / Tags
`medical-imaging` `deep-learning` `tensorflow` `keras` `mobilenetv2` `cnn` `grad-cam` `computer-vision` `chest-xray` `flask-api` `opencv` `healthcare-ai` `explainable-ai` `portfolio-project`

## LinkedIn Project Description
Built **AI-Powered Medical Image Analysis**, an educational computer vision and full-stack AI engineering demonstration classifying public pediatric chest X-ray radiographs (`NORMAL` vs `PNEUMONIA`, Kermany et al. 2018, CC BY 4.0). Audited 5,856 images for corruption, SHA-256 duplicates, perceptual hash overlap, and scoped patient-ID leakage before training and comparing a Custom Grayscale CNN (`256×256×1`, 0.9458 test ROC-AUC) against MobileNetV2 Transfer Learning (`224×224×3`, 0.9599 test ROC-AUC, 99.74% sensitivity, 9.81 MB). Deployed via a validated Flask REST API with Grad-CAM attention visualization, SQLite session history/reports, Guest Access, 18 passing pytest tests, and a responsive PACS-inspired web UI. *(Educational demonstration only — not a medical diagnostic tool.)*

## Resume Bullet Points
- Engineered an end-to-end **medical image classification pipeline** (TensorFlow/Keras, OpenCV, Flask) on 5,856 public CC BY 4.0 chest X-rays, implementing SHA-256/pHash deduplication and patient-grouped validation splitting (`0` train–test exact overlap).
- Trained and compared a **Custom Grayscale CNN (256×256×1)** against **MobileNetV2 transfer learning (224×224×3)**; selected MobileNetV2 based on validation/test ROC-AUC (`0.9599`), PR-AUC (`0.9728`), F1 (`0.8811`), and sensitivity (`99.74%`, `1` FN), transparently documenting test-set distribution shift.
- Deployed real-time inference and **Grad-CAM** explainability behind a magic-byte-validated **Flask REST API**, integrated into a responsive web workspace with downloadable HTML/JSON reports, `18/18` passing `pytest` tests, and Playwright-verified zero-error UI captures.

## Suggested Commit Plan (to publish cleanly)
```bash
git init
git add .gitignore requirements.txt .env.example config/ src/utils/
git commit -m "chore: initialize project structure, config, and dependency manifest"
git add scripts/download_dataset.py scripts/prepare_and_inspect_dataset.py data/sample/ docs/DATASET_DOCUMENTATION.md
git commit -m "data: add CC BY 4.0 dataset pipeline, leakage audit, and 20 public demo samples"
git add src/image_validation/ src/preprocessing/
git commit -m "feat: add content-based image validator and shared OpenCV preprocessing pipeline"
git add src/models/ src/evaluation/ src/explainability/ scripts/train_*.py scripts/evaluate_and_compare.py models/ outputs/
git commit -m "feat: train Custom CNN and MobileNetV2, evaluate held-out test set, and add Grad-CAM"
git add src/prediction/ backend/ frontend/ main.py START_APPLICATION.bat STOP_APPLICATION.bat
git commit -m "feat: build Flask REST API, SQLite persistence, and responsive medical AI web UI"
git add tests/ reports/ screenshots/ docs/ presentation/ README.md
git commit -m "docs: add automated tests, live screenshots, presentation deck, and documentation"
```
