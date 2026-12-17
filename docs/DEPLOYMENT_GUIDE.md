# Production & Deployment Readiness Guide

**Developed by Mohammad Tashfeen**

> This application has **not** been deployed to a public server or custom domain. Use this guide when ready to deploy responsibly.

## 1. Environment Variables (`.env`)
Copy `.env.example` to `.env` and supply a strong `FLASK_SECRET_KEY`. Set `COOKIE_SECURE=true` behind HTTPS.

## 2. Production WSGI Server (Linux / Cloud)
Do not use Flask's development server in production. Serve behind Gunicorn with 1–2 workers (each TensorFlow worker consumes ~650–800 MB RAM):
```bash
pip install gunicorn
gunicorn -w 1 --threads 4 --timeout 120 -b 0.0.0.0:8000 "backend.app:create_app()"
```

## 3. Reverse Proxy, HTTPS & Custom Domain
Place Nginx or Caddy in front of Gunicorn for automatic TLS certificates (Let's Encrypt), `client_max_body_size 11M;`, rate limiting on `/predict`, and HSTS headers.

## 4. Database & Model Storage
- **SQLite** works out-of-the-box for single-node portfolio demos. For multi-instance deployments, swap `backend/db/database.py` to PostgreSQL via SQLAlchemy.
- `models/mobilenetv2_224.keras` (`9.81 MB`) and `models/custom_cnn_256.keras` (`1.29 MB`) are compact enough for standard container images or Git LFS / cloud object storage (S3/GCS).
- Do **not** commit the 1.2 GB raw dataset to Git or Docker images; keep only the 20-image anonymized `data/sample/` library for virtual demo mode.

## 5. Enabling Optional Live Google OAuth & SMTP
- **Google OAuth 2.0:** Create OAuth Web Client credentials in Google Cloud Console, add authorized redirect URI `https://your-domain.com/api/auth/google/callback`, and populate `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and `GOOGLE_REDIRECT_URI`.
- **SMTP Email Verification:** Supply `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, and `SMTP_FROM_EMAIL` to send real verification emails instead of the local demo fallback.

## 6. Medical & Privacy Compliance Checklist
- Retain the visible educational disclaimer on homepage, upload, and prediction screens.
- Never allow clinicians or patients to use outputs for real medical decisions without regulatory clearance and clinical validation.
- Keep raw uploaded bytes strictly in memory with zero retention unless explicit consent and HIPAA/GDPR/DPDP controls are engineered.
