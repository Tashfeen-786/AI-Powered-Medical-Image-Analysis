# Final Test & Verification Report

**Developed by Mohammad Tashfeen**

## Summary Status

- **Automated Backend / ML / API Suite (`tests/test_suite.py`):** **18 passed, 0 failed** (executed 2026-12-17, `reports/pytest_report.txt`)
- **Live Browser Verification (`scripts/capture_screenshots.py`):** **24 genuine assets captured**, **0 console errors**, **0 failed HTTP requests** (`reports/browser_test_report.json`)

## Release-package and hosted-service audit (2026-12-19)

- Original uploaded archive: ZIP CRC valid; 121 files; no duplicate or unsafe archive paths; no `.env` secrets, SQLite database, Python cache, or virtual-environment content.
- Included assets: 20 sample JPEGs, 41 PNG assets (including 24 application screenshots), two valid Keras ZIP model containers, and a valid 15-slide PowerPoint deck. All 61 image files decoded successfully.
- Repository comparison: the uploaded ZIP was missing the repository's custom `LICENSE` file. A regenerated release package is required to include it.
- Render configuration: Free plan, Singapore, one instance, branch `main`, auto-deploy enabled. Logs reviewed for the initial deployment showed successful HTTP 200 requests and no recorded 5xx responses or error/warning-level entries.
- Memory observation: the 512 MiB Free instance used approximately 490–503 MB in the latest available samples. TensorFlow CPU thread defaults have therefore been constrained to 1; this does not make the service suitable for production or remove its low-memory limitation.
- Live browser retrieval from this audit session was unavailable. Render configuration and request logs were available, but the public URL could not be independently opened through the audit browser.

## Continuous integration

The repository now includes a GitHub Actions workflow that runs Python compilation, the complete `tests/test_suite.py` suite, and the verified ZIP packager on pull requests and pushes to `main`. The workflow result should be checked for the current release commit; the historical 18-test report above is not a substitute for that fresh CI run.

## Detailed Verification Matrix

| Test Category | Test Name | Status | Evidence |
|---|---|---|---|
| Dataset | Integrity & leakage report verification (`5,856` imgs, `0` overlaps) | **PASS** | `pytest` · `dataset_inspection_report.json` |
| Dataset | Bundled 20-image sample library readable | **PASS** | `pytest` · `sample_manifest.json` |
| Validation | Accepts valid chest X-ray JPEG | **PASS** | `pytest` |
| Validation | Rejects empty 0-byte upload | **PASS** | `pytest` |
| Validation | Rejects disguised text file with `.jpg` extension (magic-byte check) | **PASS** | `pytest` |
| Validation | Rejects corrupted/truncated JPEG bytes | **PASS** | `pytest` |
| Validation | Rejects unsupported extension (`.bmp`) | **PASS** | `pytest` |
| Validation | Rejects tiny image (`16×16`) | **PASS** | `pytest` |
| Validation | Rejects zero-contrast blank image | **PASS** | `pytest` |
| Validation | Rejects oversized payload (`11 MB > 10 MB`) | **PASS** | `pytest` |
| Preprocessing | CNN (`256×256×1`, `[0,1]`) & MobileNetV2 (`224×224×3`, `[-1,1]`) tensor checks | **PASS** | `pytest` |
| Augmentation | Preserves shape/dtype and applies stochastic geometric transform | **PASS** | `pytest` |
| Evaluation | Recomputed metrics exactly match saved JSON & confusion matrices | **PASS** | `pytest` |
| Model & Grad-CAM | Both `.keras` models reload & produce predictions + Grad-CAM overlay | **PASS** | `pytest` · `15_Prediction_Result.png` |
| API | `/health`, `/model-info`, `/metrics`, `/api/dataset-info`, `/api/samples`, traversal block | **PASS** | `pytest` |
| API Errors | Missing field, empty, corrupt, `.txt`, invalid model, invalid sample ID | **PASS** | `pytest` |
| API Resilience | Missing model artifact returns `503 model_unavailable` (fixed `model_size_mb` bug found during testing!) | **PASS** | `pytest` |
| Auth & Records | Guest (`Mohammad Tashfeen`), 403 guest profile block, signup, local demo email verify, login, wrong password 401, reports HTML/JSON download | **PASS** | `pytest` |
| Live UI | Desktop `1440×900` + Mobile `390×844` layout inspection & Playwright end-to-end flow | **PASS** | `screenshots/*.png` (fixed SPA 404 route, hero SVG size, mobile nav wrap, select truncation) |
| External OAuth | Live Google OAuth 2.0 sign-in | **BLOCKED (External)** | Honest status endpoint active; requires `.env` Google Cloud credentials |
| External Email | Live SMTP verification email delivery | **BLOCKED (External)** | Honest local demo token fallback active; requires `.env` SMTP credentials |

## Bugs Caught & Fixed During Testing

1. **KeyError `'model_size_mb'` in `MedicalPredictionEngine.list_models()`** when simulating missing model metadata -> fixed via `.get("model_size_mb")`, retested `18/18 PASS`.
2. **Flask SPA 404 on direct `/login`, `/signup`, `/dashboard` navigation** caused by `static_url_path=""` intercepting routes -> switched to `static_folder=None` with explicit safe static + SPA fallback.
3. **Oversized inline SVG inside `.hero-eyebrow`** on initial homepage render -> added explicit icon dimensions in `styles.css`.
4. **Hero sample caption spacing & mobile 390px navbar wrap** -> tightened captions and added `@media (max-width: 640px)` flex-wrap rules; recaptured and visually verified.
5. **TensorFlow 2.22 CPU oneDNN deadlock during eager inference** -> diagnosed via isolated benchmark; resolved with `TF_ENABLE_ONEDNN_OPTS=0` across all scripts and server startup.
