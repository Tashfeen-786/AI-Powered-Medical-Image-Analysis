# Production & Deployment Readiness Guide

**Developed by Mohammad Tashfeen**

## 1. Current hosted demonstration

The application is deployed as a Git-connected Render web service:

| Setting | Current value |
|---|---|
| Public URL | https://ai-powered-medical-image-analysis-vt5n.onrender.com |
| Git repository | https://github.com/Tashfeen-786/AI-Powered-Medical-Image-Analysis |
| Branch / auto-deploy | `main` / enabled on commits |
| Region | Singapore |
| Render plan | **Free** |
| Instances | 1 |
| Runtime | Render Python runtime |
| Build command | `pip install -r requirements.txt && pip install gunicorn` |
| Start command | `gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT "backend.app:create_app()"` |
| Health endpoints | `/health` and `/api/health` |

The current Render service is already connected to the repository. Merging a commit to `main` triggers its automatic deployment. Do not create a second service for this project.

## 2. Free-tier capacity and service behaviour

This deployment is a portfolio/demo environment, **not a production medical service**.

- The Free instance has a 512 MiB memory limit. Render telemetry on 2026-12-19 showed approximately 490–503 MB used at the latest observed samples (roughly 91–94% of the limit). This leaves limited headroom for bursts, concurrent predictions, or additional model loading.
- Keep a single Gunicorn worker. The WSGI factory now initializes only the requested Flask app (rather than also constructing an unused module-level app), avoiding a duplicate TensorFlow model load. TensorFlow inference and Grad-CAM compute sections are serialized, and TensorFlow/OpenMP thread defaults are set to 1 to reduce CPU-thread contention.
- Free web services spin down after 15 minutes without inbound traffic and typically take about a minute to start again.
- There is no persistent disk attached. Render Free services use an ephemeral filesystem. The SQLite database at `backend/db/app.db` can be lost on a restart, redeploy, or idle spin-down. Do not use the hosted application to store important accounts, records, or uploaded patient data.
- Render Free is designed for demos and testing, not production workloads. A production deployment would need suitable compute, persistent managed storage, backups, monitoring, and clinical/security governance.

## 3. Environment variables

The Render service currently has these variable names configured: `FLASK_SECRET_KEY`, `COOKIE_SECURE`, `TF_ENABLE_ONEDNN_OPTS`, `TF_CPP_MIN_LOG_LEVEL`, `OMP_NUM_THREADS`, `TF_NUM_INTRAOP_THREADS`, and `TF_NUM_INTEROP_THREADS`. Secret values are deliberately not stored in this document.

For local development, copy `.env.example` to `.env` and set a long random `FLASK_SECRET_KEY`. Set `COOKIE_SECURE=true` behind HTTPS. CPU-only environments should keep:

```dotenv
TF_ENABLE_ONEDNN_OPTS=0
TF_CPP_MIN_LOG_LEVEL=2
OMP_NUM_THREADS=1
TF_NUM_INTRAOP_THREADS=1
TF_NUM_INTEROP_THREADS=1
```

Never commit `.env`, passwords, OAuth credentials, SMTP passwords, API keys, or real patient information.

## 4. Production WSGI server

Do not use Flask's development server in production. The current Render service starts Gunicorn using the command shown in Section 1. For a larger paid instance, tune worker and thread counts only after measuring memory and inference latency; TensorFlow worker processes can each load their own model copy.

## 5. Persistent data and models

- The two model artifacts are versioned in the repository: `models/mobilenetv2_224.keras` (approximately 9.81 MB) and `models/custom_cnn_256.keras` (approximately 1.29 MB).
- The hosted demo database is SQLite and intentionally suitable only for one small demo instance. For durable user accounts and prediction metadata, migrate to managed PostgreSQL and design backup, retention, access-control, and privacy policies.
- Do not upload raw dataset archives or real patient records. The repository includes only 20 de-identified public research samples for demonstration. Uploaded image bytes are processed in memory and are not intentionally stored by the application.

## 6. Optional Google OAuth and SMTP

- **Google OAuth 2.0:** Configure `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and `GOOGLE_REDIRECT_URI` only after setting the exact production callback URL in Google Cloud Console.
- **SMTP Email Verification:** Configure `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, and `SMTP_FROM_EMAIL`. Render Free blocks outbound SMTP ports 25, 465, and 587, so live email delivery requires a supported provider/integration and suitable networking/plan; the current app's local demo verification flow does not send mail.

## 7. Medical and privacy limits

- This project classifies pediatric AP chest X-rays into **NORMAL** and **PNEUMONIA** only. It does not analyze MRI, CT, fractures, tumors, or other diseases.
- The held-out test-set report records MobileNetV2 specificity of 55.56% at the validation-tuned threshold, including 104 false positives among 234 NORMAL test images. The model is not clinically validated and must not be used for screening, diagnosis, triage, treatment, or medical decisions.
- Grad-CAM visualizations are explanatory illustrations of model activation, not evidence of a disease location.
- Keep the visible educational disclaimer on the homepage, upload, and prediction screens. Never load identifiable patient images into the public demo.

## 8. Deployment verification

After each merge to `main`:
1. Confirm the GitHub Actions quality workflow is green.
2. Confirm the Render deploy for the same commit reaches **Live**.
3. Check `/health` and `/api/health`, then exercise guest access, sample prediction, model information, metrics, and comparison endpoints.
4. Review Render error logs, HTTP 5xx logs, and memory metrics. Investigate any memory trend close to the 512 MiB limit.
5. Confirm the packaged release ZIP passes `python scripts/package_release.py --output <path>` and its CRC check.

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 -m pytest -q tests/test_suite.py
py -3.12 scripts/package_release.py --output .\\Mohammad_Tashfeen_AI_Medical_Image_Analysis_VERIFIED.zip
```
