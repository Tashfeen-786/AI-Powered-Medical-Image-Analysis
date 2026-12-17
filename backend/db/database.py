"""SQLite database initialization and repository helpers for the Medical AI web app."""

from __future__ import annotations

import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from werkzeug.security import check_password_hash, generate_password_hash

from src.utils.config import DB_PATH, GUEST_DISPLAY_NAME


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AppDatabase:
    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path or DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    auth_provider TEXT NOT NULL DEFAULT 'local',
                    role TEXT NOT NULL DEFAULT 'Researcher / Student',
                    organization TEXT NOT NULL DEFAULT 'Independent Portfolio Demo',
                    email_verified INTEGER NOT NULL DEFAULT 0,
                    verification_token TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
                    is_guest INTEGER NOT NULL DEFAULT 0,
                    display_name TEXT NOT NULL,
                    email TEXT,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_settings (
                    owner_key TEXT PRIMARY KEY,
                    default_model_key TEXT NOT NULL DEFAULT 'mobilenetv2_224',
                    show_gradcam INTEGER NOT NULL DEFAULT 1,
                    include_preprocessing INTEGER NOT NULL DEFAULT 1,
                    high_contrast_viewer INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner_key TEXT NOT NULL,
                    is_guest INTEGER NOT NULL DEFAULT 0,
                    image_label TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    sample_id TEXT,
                    model_key TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    pneumonia_probability REAL NOT NULL,
                    normal_probability REAL NOT NULL,
                    threshold_used REAL NOT NULL,
                    processing_time_ms REAL NOT NULL,
                    image_width INTEGER,
                    image_height INTEGER,
                    image_format TEXT,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner_key TEXT NOT NULL,
                    title TEXT NOT NULL,
                    report_type TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS metadata_store (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def set_metadata(self, key: str, value: Any) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO metadata_store (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at
                """,
                (key, json.dumps(value), _utcnow_iso()),
            )

    # ---------- Users & Auth ----------

    def create_user(self, email: str, full_name: str, password: str) -> dict:
        email_norm = email.strip().lower()
        now = _utcnow_iso()
        ver_token = secrets.token_urlsafe(18)
        pw_hash = generate_password_hash(password)
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO users (email, full_name, password_hash, email_verified, verification_token, created_at, updated_at)
                VALUES (?, ?, ?, 0, ?, ?, ?)
                """,
                (email_norm, full_name.strip(), pw_hash, ver_token, now, now),
            )
            uid = cur.lastrowid
            conn.execute(
                "INSERT OR IGNORE INTO user_settings (owner_key, updated_at) VALUES (?, ?)",
                (f"user:{uid}", now),
            )
        return self.get_user_by_id(uid)  # type: ignore[return-value]

    def get_user_by_email(self, email: str) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, user_id: int) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def verify_password(self, email: str, password: str) -> Optional[dict]:
        user = self.get_user_by_email(email)
        if not user:
            return None
        if not check_password_hash(user["password_hash"], password):
            return None
        return user

    def mark_email_verified(self, token: str) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute("SELECT id FROM users WHERE verification_token = ?", (token.strip(),)).fetchone()
            if not row:
                return None
            uid = row["id"]
            conn.execute(
                "UPDATE users SET email_verified = 1, verification_token = NULL, updated_at = ? WHERE id = ?",
                (_utcnow_iso(), uid),
            )
        return self.get_user_by_id(uid)

    def update_user_profile(self, user_id: int, full_name: str, role: str, organization: str) -> dict:
        with self.connect() as conn:
            conn.execute(
                "UPDATE users SET full_name = ?, role = ?, organization = ?, updated_at = ? WHERE id = ?",
                (full_name.strip(), role.strip(), organization.strip(), _utcnow_iso(), user_id),
            )
        return self.get_user_by_id(user_id)  # type: ignore[return-value]

    # ---------- Sessions ----------

    def create_session(self, user: Optional[dict] = None, is_guest: bool = False) -> dict:
        token = secrets.token_urlsafe(32)
        now = datetime.now(timezone.utc)
        expires = now + timedelta(days=7 if not is_guest else 2)
        if is_guest or user is None:
            uid = None
            display_name = GUEST_DISPLAY_NAME
            email = None
            flag = 1
        else:
            uid = int(user["id"])
            display_name = user["full_name"]
            email = user["email"]
            flag = 0
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (token, user_id, is_guest, display_name, email, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (token, uid, flag, display_name, email, now.isoformat(timespec="seconds"), expires.isoformat(timespec="seconds")),
            )
        return {
            "token": token,
            "user_id": uid,
            "is_guest": bool(flag),
            "display_name": display_name,
            "email": email,
            "expires_at": expires.isoformat(timespec="seconds"),
        }

    def get_session(self, token: str) -> Optional[dict]:
        if not token:
            return None
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE token = ?", (token,)).fetchone()
            if not row:
                return None
            sess = dict(row)
            # Check expiry
            try:
                exp = datetime.fromisoformat(sess["expires_at"])
                if exp < datetime.now(timezone.utc):
                    conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                    return None
            except ValueError:
                pass
            sess["is_guest"] = bool(sess["is_guest"])
            if sess["user_id"] is not None:
                urow = conn.execute(
                    "SELECT id, email, full_name, role, organization, email_verified, auth_provider, created_at FROM users WHERE id = ?",
                    (sess["user_id"],),
                ).fetchone()
                sess["user"] = dict(urow) if urow else None
                if urow:
                    sess["display_name"] = urow["full_name"]
                    sess["email"] = urow["email"]
            else:
                sess["user"] = None
            return sess

    def delete_session(self, token: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))

    @staticmethod
    def owner_key_from_session(sess: Optional[dict]) -> str:
        if not sess:
            return "anonymous"
        if sess.get("user_id") is not None:
            return f"user:{sess['user_id']}"
        return f"guest:{sess['token'][:16]}"

    # ---------- Settings ----------

    def get_settings(self, owner_key: str) -> dict:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM user_settings WHERE owner_key = ?", (owner_key,)).fetchone()
            if not row:
                return {
                    "default_model_key": "mobilenetv2_224",
                    "show_gradcam": True,
                    "include_preprocessing": True,
                    "high_contrast_viewer": False,
                }
            d = dict(row)
            return {
                "default_model_key": d["default_model_key"],
                "show_gradcam": bool(d["show_gradcam"]),
                "include_preprocessing": bool(d["include_preprocessing"]),
                "high_contrast_viewer": bool(d["high_contrast_viewer"]),
            }

    def save_settings(self, owner_key: str, payload: dict) -> dict:
        cur = self.get_settings(owner_key)
        default_model = payload.get("default_model_key", cur["default_model_key"])
        if default_model not in ("mobilenetv2_224", "custom_cnn_256"):
            default_model = "mobilenetv2_224"
        show_gc = 1 if payload.get("show_gradcam", cur["show_gradcam"]) else 0
        inc_pp = 1 if payload.get("include_preprocessing", cur["include_preprocessing"]) else 0
        hc = 1 if payload.get("high_contrast_viewer", cur["high_contrast_viewer"]) else 0
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO user_settings (owner_key, default_model_key, show_gradcam, include_preprocessing, high_contrast_viewer, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(owner_key) DO UPDATE SET
                    default_model_key=excluded.default_model_key,
                    show_gradcam=excluded.show_gradcam,
                    include_preprocessing=excluded.include_preprocessing,
                    high_contrast_viewer=excluded.high_contrast_viewer,
                    updated_at=excluded.updated_at
                """,
                (owner_key, default_model, show_gc, inc_pp, hc, _utcnow_iso()),
            )
        return self.get_settings(owner_key)

    # ---------- Predictions ----------

    def record_prediction(self, owner_key: str, is_guest: bool, record: dict) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    owner_key, is_guest, image_label, source_type, sample_id,
                    model_key, model_name, model_version, predicted_class,
                    pneumonia_probability, normal_probability, threshold_used,
                    processing_time_ms, image_width, image_height, image_format, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    owner_key,
                    1 if is_guest else 0,
                    record["image_label"],
                    record["source_type"],
                    record.get("sample_id"),
                    record["model_key"],
                    record["model_name"],
                    record["model_version"],
                    record["predicted_class"],
                    float(record["pneumonia_probability"]),
                    float(record["normal_probability"]),
                    float(record["threshold_used"]),
                    float(record["processing_time_ms"]),
                    record.get("image_width"),
                    record.get("image_height"),
                    record.get("image_format"),
                    record.get("notes", ""),
                    _utcnow_iso(),
                ),
            )
            return int(cur.lastrowid)

    def list_predictions(self, owner_key: str, limit: int = 50) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions WHERE owner_key = ? ORDER BY id DESC LIMIT ?",
                (owner_key, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def count_predictions(self, owner_key: str) -> dict:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) as total,
                       SUM(CASE WHEN predicted_class='NORMAL' THEN 1 ELSE 0 END) as normal_cnt,
                       SUM(CASE WHEN predicted_class='PNEUMONIA' THEN 1 ELSE 0 END) as pneumonia_cnt
                FROM predictions WHERE owner_key = ?
                """,
                (owner_key,),
            ).fetchone()
            return {
                "total": int(row["total"] or 0),
                "normal": int(row["normal_cnt"] or 0),
                "pneumonia": int(row["pneumonia_cnt"] or 0),
            }

    def delete_prediction(self, owner_key: str, pred_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM predictions WHERE id = ? AND owner_key = ?", (pred_id, owner_key))
            return cur.rowcount > 0

    def clear_predictions(self, owner_key: str) -> int:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM predictions WHERE owner_key = ?", (owner_key,))
            return cur.rowcount

    # ---------- Reports ----------

    def save_report(self, owner_key: str, title: str, report_type: str, model_key: str, summary: dict) -> dict:
        now = _utcnow_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO reports (owner_key, title, report_type, model_key, summary_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (owner_key, title, report_type, model_key, json.dumps(summary), now),
            )
            rid = cur.lastrowid
        return self.get_report(owner_key, int(rid))  # type: ignore[return-value]

    def list_reports(self, owner_key: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, title, report_type, model_key, created_at FROM reports WHERE owner_key = ? ORDER BY id DESC",
                (owner_key,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_report(self, owner_key: str, report_id: int) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM reports WHERE id = ? AND owner_key = ?",
                (report_id, owner_key),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["summary"] = json.loads(d.pop("summary_json"))
            return d
