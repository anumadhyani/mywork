import os


def _load_dotenv(path=".env"):
    if not os.path.exists(path):
        return
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    except OSError:
        pass


_load_dotenv()

import hashlib
import hmac
import ipaddress
import json
import re
import secrets
import sqlite3
import tempfile
import time
from datetime import datetime, timedelta, timezone
import urllib.parse
import urllib.request

import requests

from flask import Flask, jsonify, request, g, send_from_directory
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.middleware.proxy_fix import ProxyFix

import jwt
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import id_token as google_id_token

from model import DEFAULT_MODEL_PATH, embedding_stack_status, predict_image, start_embedding_download


app = Flask(__name__)

# Kick off a background download of the embedding ONNX if it's too large to
# ship in git (e.g. the 351MB CLIP backbone) and EMBEDDING_ONNX_URL is set.
start_embedding_download()
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)
CORS(app)

_ANALYTICS_DB_PATH = os.getenv("ANALYTICS_DB_PATH", os.path.join(os.getcwd(), "analytics.sqlite3"))
_GEO_CACHE_TTL_SECONDS = int(os.getenv("GEO_CACHE_TTL_SECONDS", "86400"))
_GEO_FAILURE_CACHE_TTL_SECONDS = int(os.getenv("GEO_FAILURE_CACHE_TTL_SECONDS", "300"))
_geo_cache = {}
_DATABASE_URL = os.getenv("DATABASE_URL")
_ANALYTICS_RETENTION_DAYS = int(os.getenv("ANALYTICS_RETENTION_DAYS", "30"))
_USER_ANALYSIS_RETENTION_DAYS = int(os.getenv("USER_ANALYSIS_RETENTION_DAYS", "365"))
_analytics_last_cleanup_ts = 0.0

_API_KEY_PREFIX_LEN = int(os.getenv("API_KEY_PREFIX_LEN", "24"))
_API_KEY_HEADER = "X-API-Key"
_API_KEY_HMAC_ENV_PREFIX = "API_KEY_HMAC_SECRET_V"
_ADMIN_IP_ALLOWLIST = os.getenv("ADMIN_IP_ALLOWLIST", "")

_WEB_APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_app")
_WEB_GOOGLE_CLIENT_ID = os.getenv(
    "GOOGLE_WEB_CLIENT_ID",
    "536678576997-0a9sh9q0vskqkrm57nakqsqt53nic0rr.apps.googleusercontent.com",
)

_API_IP_SAFETY_LIMIT = os.getenv("API_IP_SAFETY_LIMIT", "60 per minute")
_PUBLIC_C2PA_IP_LIMIT = os.getenv("PUBLIC_C2PA_IP_LIMIT", "15 per minute")
_PUBLIC_REQUEST_LIMIT = os.getenv("PUBLIC_REQUEST_LIMIT", "5 per hour")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_JWT_DAILY_LIMIT = int(os.getenv("JWT_DAILY_LIMIT", "500"))
_JWT_HOURLY_LIMIT = int(os.getenv("JWT_HOURLY_LIMIT", "120"))
_JWT_BURST_PER_SECOND = int(os.getenv("JWT_BURST_PER_SECOND", "3"))

# --- First-party JWT auth (issued after Google sign-in) ---
_JWT_SECRET = os.getenv("JWT_SECRET", "")
_JWT_ISSUER = os.getenv("JWT_ISSUER", "mywork")
_JWT_AUDIENCE = os.getenv("JWT_AUDIENCE", "mywork")
_GOOGLE_ALLOWED_CLIENT_IDS = [
    s.strip() for s in os.getenv("GOOGLE_ALLOWED_CLIENT_IDS", "").split(",") if s.strip()
]

_auth_schema_ready = False

limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[],
    storage_uri=os.getenv("RATELIMIT_STORAGE_URI", "memory://"),
)
limiter.init_app(app)


def _sqlite_conn():
    conn = sqlite3.connect(_ANALYTICS_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _pg_conn():
    import psycopg2

    return psycopg2.connect(_DATABASE_URL)


def _env_hmac_secret(version: int):
    return os.getenv(f"{_API_KEY_HMAC_ENV_PREFIX}{int(version)}")


def _parse_api_key(raw_key: str):
    k = (raw_key or "").strip()
    if not k:
        return None

    # Expected format: mw_live_<random> (or mw_test_<random> later)
    if "_" not in k:
        return None
    parts = k.split("_", 2)
    if len(parts) < 3:
        return None

    rand = parts[2]
    if not rand or len(rand) < _API_KEY_PREFIX_LEN:
        return None

    return rand[:_API_KEY_PREFIX_LEN], k


def _hmac_sha256(secret: str, msg: str) -> str:
    return hmac.new(secret.encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).hexdigest()


# --- JWT helpers ---
def _jwt_enabled() -> bool:
    # If JWT_SECRET isn't set, we keep the API-key auth path working but disable JWT issuance/verification.
    return bool((_JWT_SECRET or "").strip())


def _issue_jwt(sub: str, email: str | None, name: str | None, picture: str | None):
    if not _jwt_enabled():
        return None

    now = datetime.now(timezone.utc)
    # Default: 7 days so the extension/mobile can stay logged in.
    exp = now + timedelta(hours=int(os.getenv("JWT_TTL_HOURS", "168")))
    payload = {
        "iss": _JWT_ISSUER,
        "aud": _JWT_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "sub": sub,
        "email": email,
        "name": name,
        "picture": picture,
    }
    token = jwt.encode(payload, _JWT_SECRET, algorithm="HS256")
    return {"access_token": token, "token_type": "bearer", "expires_at": exp.isoformat()}


def _verify_bearer_jwt() -> dict | None:
    if not _jwt_enabled():
        return None

    # Accept first-party JWTs via Authorization: Bearer <jwt>
    auth = (request.headers.get("Authorization") or "").strip()
    if not auth.lower().startswith("bearer "):
        return None

    token = auth.split(" ", 1)[1].strip()
    if not token:
        return None

    try:
        payload = jwt.decode(
            token,
            _JWT_SECRET,
            algorithms=["HS256"],
            audience=_JWT_AUDIENCE,
            issuer=_JWT_ISSUER,
        )
        return payload
    except Exception:
        return None


# --- Google token verification helpers ---
def _google_tokeninfo(access_token: str) -> dict | None:
    # We use the tokeninfo endpoint to validate the Google access token returned by chrome.identity.
    at = (access_token or "").strip()
    if not at:
        return None

    url = "https://oauth2.googleapis.com/tokeninfo?" + urllib.parse.urlencode({"access_token": at})
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None
        if data.get("error"):
            return None
        return data
    except Exception:
        return None


def _google_userinfo(access_token: str) -> dict | None:
    # Fallback: tokeninfo for access_token doesn't always include a stable user identifier.
    # The userinfo endpoint returns `sub` (OpenID Connect subject) when the right scopes are present.
    at = (access_token or "").strip()
    if not at:
        return None

    req = urllib.request.Request(
        "https://www.googleapis.com/oauth2/v3/userinfo",
        headers={"Authorization": f"Bearer {at}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None
        if data.get("error"):
            return None
        return data
    except Exception:
        return None


def _verify_google_id_token(id_token: str) -> dict | None:
    # If clients provide an ID token instead of an access token, verify its signature and claims.
    tok = (id_token or "").strip()
    if not tok:
        return None

    try:
        req = GoogleAuthRequest()
        info = google_id_token.verify_oauth2_token(tok, req)
        if not isinstance(info, dict):
            return None
        aud = info.get("aud")
        if _GOOGLE_ALLOWED_CLIENT_IDS and aud not in _GOOGLE_ALLOWED_CLIENT_IDS:
            return None
        return info
    except Exception:
        return None


# --- Auth endpoint: exchange Google token -> first-party JWT ---
@app.post("/auth/google")
@limiter.limit("20 per minute")
def auth_google():
    if not _jwt_enabled():
        return jsonify({"error": "jwt_not_configured"}), 500

    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify({"error": "invalid_request"}), 400

    idt = body.get("id_token")
    at = body.get("access_token")

    info = None
    if isinstance(idt, str) and idt.strip():
        # Prefer ID token flow when available (strong audience checks, richer profile claims).
        info = _verify_google_id_token(idt)
        if info is None:
            return jsonify({"error": "invalid_google_token"}), 401

        sub = str(info.get("sub") or "")
        if not sub:
            return jsonify({"error": "invalid_google_token"}), 401

        token = _issue_jwt(
            sub=f"google:{sub}",
            email=info.get("email"),
            name=info.get("name"),
            picture=info.get("picture"),
        )
        return jsonify(token)

    if isinstance(at, str) and at.strip():
        # chrome.identity returns an access token; validate it with tokeninfo and mint our JWT.
        ti = _google_tokeninfo(at)
        if ti is None:
            return jsonify({"error": "invalid_google_token"}), 401

        # tokeninfo may not include `user_id` for all token types; userinfo also provides profile details.
        ui = _google_userinfo(at) or {}
        sub = str(ti.get("user_id") or ui.get("sub") or ui.get("id") or "")
        email = ti.get("email") or ui.get("email")
        if not sub:
            return jsonify({"error": "invalid_google_token"}), 401

        token = _issue_jwt(
            sub=f"google:{sub}",
            email=email,
            name=ui.get("name"),
            picture=ui.get("picture"),
        )
        return jsonify(token)

    return jsonify({"error": "missing_google_token"}), 400


def _handle_c2pa_request():
    if "file" not in request.files:
        return jsonify({"error": "No file part", "status": "failure"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "No selected file", "status": "failure"}), 400

    suffix = os.path.splitext(f.filename)[1] or ".jpg"
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            f.save(tmp_path)

        try:
            import c2pa  # type: ignore
        except Exception as e:
            _record_analysis_result("c2pa", tmp_path, error=e, file_mime=f.mimetype)
            return jsonify({"error": f"c2pa-python is not available: {str(e)}", "status": "failure"}), 500

        settings = None
        verify = request.args.get("verify", "false").lower() in ("1", "true", "yes")
        if verify:
            settings = c2pa.Settings.from_dict({"verify": {"verify_cert_anchors": False}})

        try:
            with c2pa.Context(settings) as context:
                with c2pa.Reader(tmp_path, context=context) as reader:
                    detailed_raw = reader.detailed_json()
                    try:
                        active_manifest = reader.get_active_manifest()
                    except Exception:
                        active_manifest = None
            detailed = _parse_c2pa_detailed(detailed_raw)
            if isinstance(active_manifest, dict) and active_manifest:
                detailed["active_manifest"] = active_manifest
        except c2pa.C2paError.ManifestNotFound:
            detailed = {"manifest_store": {}, "active_manifest": None, "credentials_found": False}

        c2pa_label = _c2pa_result_label(detailed)
        c2pa_origin = _c2pa_origin(detailed)
        provenance_source = _friendly_c2pa_source(c2pa_origin)
        c2pa_actions, digital_source_types = _c2pa_actions_and_types(detailed)
        ai_source_type = bool(set(digital_source_types) & _AI_DIGITAL_SOURCE_TYPES)
        ai_provenance = provenance_source in _AI_PROVENANCE_SOURCES or ai_source_type
        _record_analysis_result(
            "c2pa",
            tmp_path,
            result={
                "label": c2pa_label,
                "band": c2pa_label,
                "origin": c2pa_origin,
                "provenance_source": provenance_source,
                "pred": 1 if ai_provenance else None,
            },
            file_mime=f.mimetype,
        )
        return jsonify(
            {
                "status": "success",
                "credentials_found": c2pa_label == "credentials_found",
                "result_band": c2pa_label,
                "origin": c2pa_origin,
                "source": provenance_source,
                "ai_provenance": ai_provenance,
                "actions": c2pa_actions,
                "digital_source_types": digital_source_types,
                "c2pa": detailed,
            }
        )
    except Exception as e:
        _record_analysis_result("c2pa", tmp_path, error=e, file_mime=f.mimetype)
        return jsonify({"error": f"C2PA read failed: {str(e)}", "status": "failure"}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _admin_allowlisted(ip: str) -> bool:
    allow = (_ADMIN_IP_ALLOWLIST or "").strip()
    if not allow:
        return True

    try:
        ip_obj = ipaddress.ip_address(ip)
    except Exception:
        return False

    for part in [p.strip() for p in allow.split(",") if p.strip()]:
        try:
            if "/" in part:
                if ip_obj in ipaddress.ip_network(part, strict=False):
                    return True
            else:
                if ip_obj == ipaddress.ip_address(part):
                    return True
        except Exception:
            continue
    return False


def _admin_guard():
    _ensure_auth_schema()
    ip = _get_client_ip()
    if not _admin_allowlisted(ip):
        _admin_audit("admin_denied_ip", {"ip": ip})
        app.logger.warning("admin_denied_ip ip=%s", ip)
        return jsonify({"status": "failure", "error": "Unauthorized"}), 401

    token = os.getenv("ADMIN_TOKEN")
    if not (token or "").strip():
        _admin_audit("admin_denied_missing_token", {"ip": ip})
        app.logger.warning("admin_denied_missing_token ip=%s", ip)
        return jsonify({"status": "failure", "error": "Unauthorized"}), 401
    supplied = request.headers.get("X-Admin-Token") or request.args.get("token")
    if token and supplied != token:
        _admin_audit("admin_denied_token", {"ip": ip})
        app.logger.warning("admin_denied_token ip=%s", ip)
        return jsonify({"status": "failure", "error": "Unauthorized"}), 401

    return None


def _require_api_key():
    raw = request.headers.get(_API_KEY_HEADER)
    parsed = _parse_api_key(raw or "")
    if not parsed:
        app.logger.info("auth_failed reason=missing_or_malformed_key")
        return None
    prefix, full = parsed

    if not _DATABASE_URL:
        app.logger.error("auth_failed reason=no_database_url")
        return None

    conn = _pg_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, key_hash, hmac_version, revoked_at, expires_at, plan_id
            FROM api_keys
            WHERE key_prefix = %s
            """,
            (prefix,),
        )
        row = cur.fetchone()
        if not row:
            app.logger.info("auth_failed reason=unknown_prefix")
            return None

        api_key_id, key_hash, hmac_version, revoked_at, expires_at, plan_id = row
        if revoked_at is not None:
            app.logger.info("auth_failed reason=revoked_key api_key_id=%s", api_key_id)
            return None
        if expires_at is not None and isinstance(expires_at, datetime):
            if expires_at < datetime.now(timezone.utc):
                app.logger.info("auth_failed reason=expired_key api_key_id=%s", api_key_id)
                return None

        secret = _env_hmac_secret(int(hmac_version or 1))
        if not secret:
            app.logger.error("auth_failed reason=missing_hmac_secret version=%s", hmac_version)
            return None

        calc = _hmac_sha256(secret, full)
        if not hmac.compare_digest(str(key_hash or ""), calc):
            app.logger.info("auth_failed reason=hmac_mismatch api_key_id=%s", api_key_id)
            return None

        cur.execute(
            """
            SELECT daily_limit, hourly_limit, burst_per_second
            FROM plans
            WHERE id = %s
            """,
            (plan_id,),
        )
        prow = cur.fetchone()
        if not prow:
            app.logger.error("auth_failed reason=missing_plan api_key_id=%s plan_id=%s", api_key_id, plan_id)
            return None

        daily_limit, hourly_limit, burst_per_second = prow
        g.api_key_id = int(api_key_id)
        g.api_plan = {
            "daily_limit": int(daily_limit),
            "hourly_limit": int(hourly_limit),
            "burst_per_second": int(burst_per_second),
        }
        return g.api_key_id
    finally:
        conn.close()


def _plan_limit_string():
    if getattr(g, "api_key_id", None):
        plan = getattr(g, "api_plan", None) or {}
        daily = int(plan.get("daily_limit", 0) or 0)
        hourly = int(plan.get("hourly_limit", 0) or 0)
        burst = int(plan.get("burst_per_second", 0) or 0)
        if daily <= 0 or hourly <= 0 or burst <= 0:
            return "1 per day"
        return f"{daily} per day; {hourly} per hour; {burst} per second"

    if getattr(g, "user_sub", None):
        return f"{_JWT_DAILY_LIMIT} per day; {_JWT_HOURLY_LIMIT} per hour; {_JWT_BURST_PER_SECOND} per second"

    return "1 per day"


def _plan_limit_key():
    api_key_id = getattr(g, "api_key_id", None)
    if api_key_id:
        return f"api_key:{api_key_id}"

    user_sub = getattr(g, "user_sub", None)
    if user_sub:
        return f"user:{user_sub}"

    return "anonymous"


def _admin_audit(action: str, details: dict | None = None):
    if not _DATABASE_URL:
        return
    try:
        _ensure_auth_schema()
        conn = _pg_conn()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO admin_audit (ts_utc, action, actor, ip, details_json)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    datetime.now(timezone.utc),
                    action,
                    (request.headers.get("X-Admin-Actor") or ""),
                    _get_client_ip(),
                    (json.dumps(details) if details else None),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


def _maybe_cleanup_analytics():
    global _analytics_last_cleanup_ts

    now = time.time()
    if now - _analytics_last_cleanup_ts < 3600:
        return

    anonymous_cutoff = datetime.now(timezone.utc) - timedelta(days=_ANALYTICS_RETENTION_DAYS)
    user_cutoff = datetime.now(timezone.utc) - timedelta(days=_USER_ANALYSIS_RETENTION_DAYS)

    try:
        if _DATABASE_URL:
            conn = _pg_conn()
            try:
                cur = conn.cursor()
                cur.execute("DELETE FROM api_requests WHERE ts_utc < %s", (anonymous_cutoff,))
                cur.execute(
                    "DELETE FROM analysis_results WHERE ts_utc < %s AND user_sub IS NULL AND api_key_id IS NULL",
                    (anonymous_cutoff,),
                )
                cur.execute(
                    "DELETE FROM analysis_results WHERE ts_utc < %s AND (user_sub IS NOT NULL OR api_key_id IS NOT NULL)",
                    (user_cutoff,),
                )
                conn.commit()
            finally:
                conn.close()
        else:
            conn = _sqlite_conn()
            try:
                conn.execute("DELETE FROM api_requests WHERE ts_utc < ?", (anonymous_cutoff.isoformat(),))
                conn.execute(
                    "DELETE FROM analysis_results WHERE ts_utc < ? AND user_sub IS NULL AND api_key_id IS NULL",
                    (anonymous_cutoff.isoformat(),),
                )
                conn.execute(
                    "DELETE FROM analysis_results WHERE ts_utc < ? AND (user_sub IS NOT NULL OR api_key_id IS NOT NULL)",
                    (user_cutoff.isoformat(),),
                )
                conn.commit()
            finally:
                conn.close()
    except Exception:
        pass

    _analytics_last_cleanup_ts = now


def _ensure_api_key_requests_schema():
    if _DATABASE_URL:
        conn = _pg_conn()
        try:
            conn.cursor().execute(
                """
                CREATE TABLE IF NOT EXISTS api_key_requests (
                  id BIGSERIAL PRIMARY KEY,
                  ts_utc TIMESTAMPTZ NOT NULL,
                  name TEXT,
                  email TEXT NOT NULL,
                  company TEXT,
                  use_case TEXT,
                  ip TEXT,
                  status TEXT NOT NULL DEFAULT 'pending'
                )
                """
            )
            conn.commit()
        finally:
            conn.close()
    else:
        conn = _sqlite_conn()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_key_requests (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  ts_utc TEXT NOT NULL,
                  name TEXT,
                  email TEXT NOT NULL,
                  company TEXT,
                  use_case TEXT,
                  ip TEXT,
                  status TEXT NOT NULL DEFAULT 'pending'
                )
                """
            )
            conn.commit()
        finally:
            conn.close()


def _ensure_eval_schema():
    if _DATABASE_URL:
        conn = _pg_conn()
        try:
            conn.cursor().execute(
                """
                CREATE TABLE IF NOT EXISTS eval_reports (
                  id BIGSERIAL PRIMARY KEY,
                  ts_utc TIMESTAMPTZ NOT NULL,
                  agent TEXT,
                  api_url TEXT,
                  n_samples INTEGER,
                  accuracy_decided DOUBLE PRECISION,
                  accuracy_all DOUBLE PRECISION,
                  real_fp_rate DOUBLE PRECISION,
                  ai_recall DOUBLE PRECISION,
                  uncertain_share DOUBLE PRECISION,
                  errors INTEGER,
                  latency_p95_ms INTEGER,
                  details_json TEXT
                )
                """
            )
            conn.commit()
        finally:
            conn.close()
    else:
        conn = _sqlite_conn()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_reports (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  ts_utc TEXT NOT NULL,
                  agent TEXT,
                  api_url TEXT,
                  n_samples INTEGER,
                  accuracy_decided REAL,
                  accuracy_all REAL,
                  real_fp_rate REAL,
                  ai_recall REAL,
                  uncertain_share REAL,
                  errors INTEGER,
                  latency_p95_ms INTEGER,
                  details_json TEXT
                )
                """
            )
            conn.commit()
        finally:
            conn.close()


def _ensure_analytics_schema():
    if _DATABASE_URL:
        conn = _pg_conn()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS api_requests (
                  id BIGSERIAL PRIMARY KEY,
                  ts_utc TIMESTAMPTZ NOT NULL,
                  ip TEXT,
                  method TEXT,
                  path TEXT,
                  status_code INTEGER,
                  country TEXT,
                  region TEXT,
                  city TEXT
                )
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_api_requests_ts ON api_requests(ts_utc)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_api_requests_ip ON api_requests(ip)")
            cur.execute("ALTER TABLE api_requests ADD COLUMN IF NOT EXISTS api_key_id BIGINT")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_api_requests_api_key_id ON api_requests(api_key_id)")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_results (
                  id BIGSERIAL PRIMARY KEY,
                  ts_utc TIMESTAMPTZ NOT NULL,
                  analysis_type TEXT NOT NULL,
                  endpoint TEXT NOT NULL,
                  channel TEXT NOT NULL,
                  status TEXT NOT NULL,
                  result_label TEXT,
                  result_band TEXT,
                  confidence_real DOUBLE PRECISION,
                  confidence_ai DOUBLE PRECISION,
                  p_ai DOUBLE PRECISION,
                  backend TEXT,
                  pred INTEGER,
                  uncertain BOOLEAN,
                  image_sha256 TEXT,
                  image_bytes BIGINT,
                  file_mime TEXT,
                  ip TEXT,
                  country TEXT,
                  region TEXT,
                  city TEXT,
                  api_key_id BIGINT,
                  user_sub TEXT,
                  user_email TEXT,
                  user_name TEXT,
                  provenance_source TEXT,
                  error TEXT
                )
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_ts ON analysis_results(ts_utc)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_type_band ON analysis_results(analysis_type, result_band)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_channel ON analysis_results(channel)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_geo ON analysis_results(country, region)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_image_hash ON analysis_results(image_sha256)")
            cur.execute("ALTER TABLE analysis_results ADD COLUMN IF NOT EXISTS user_sub TEXT")
            cur.execute("ALTER TABLE analysis_results ADD COLUMN IF NOT EXISTS user_email TEXT")
            cur.execute("ALTER TABLE analysis_results ADD COLUMN IF NOT EXISTS user_name TEXT")
            cur.execute("ALTER TABLE analysis_results ADD COLUMN IF NOT EXISTS provenance_source TEXT")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_user_ts ON analysis_results(user_sub, ts_utc)")
            conn.commit()
        finally:
            conn.close()
        return

    conn = _sqlite_conn()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS api_requests (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              ts_utc TEXT NOT NULL,
              ip TEXT,
              method TEXT,
              path TEXT,
              status_code INTEGER,
              country TEXT,
              region TEXT,
              city TEXT,
              api_key_id INTEGER
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_api_requests_ts ON api_requests(ts_utc)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_api_requests_ip ON api_requests(ip)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_api_requests_api_key_id ON api_requests(api_key_id)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_results (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              ts_utc TEXT NOT NULL,
              analysis_type TEXT NOT NULL,
              endpoint TEXT NOT NULL,
              channel TEXT NOT NULL,
              status TEXT NOT NULL,
              result_label TEXT,
              result_band TEXT,
              confidence_real REAL,
              confidence_ai REAL,
              p_ai REAL,
              backend TEXT,
              pred INTEGER,
              uncertain INTEGER,
              image_sha256 TEXT,
              image_bytes INTEGER,
              file_mime TEXT,
              ip TEXT,
              country TEXT,
              region TEXT,
              city TEXT,
              api_key_id INTEGER,
              user_sub TEXT,
              user_email TEXT,
              user_name TEXT,
              provenance_source TEXT,
              error TEXT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_ts ON analysis_results(ts_utc)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_type_band ON analysis_results(analysis_type, result_band)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_channel ON analysis_results(channel)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_geo ON analysis_results(country, region)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_image_hash ON analysis_results(image_sha256)")
        for column, definition in (
            ("user_sub", "TEXT"),
            ("user_email", "TEXT"),
            ("user_name", "TEXT"),
            ("provenance_source", "TEXT"),
        ):
            try:
                conn.execute(f"ALTER TABLE analysis_results ADD COLUMN {column} {definition}")
            except sqlite3.OperationalError:
                pass
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analysis_results_user_ts ON analysis_results(user_sub, ts_utc)")
        conn.commit()
    finally:
        conn.close()


def _client_channel():
    channel = (request.headers.get("X-Client-Channel") or "").strip().lower()
    channel = "".join(ch for ch in channel if ch.isalnum() or ch in ("-", "_"))
    if channel:
        return channel[:64]

    origin = (request.headers.get("Origin") or "").lower()
    if origin.startswith("chrome-extension://"):
        return "chrome_extension"

    user_agent = (request.headers.get("User-Agent") or "").lower()
    if "expo" in user_agent or "okhttp" in user_agent:
        return "mobile_app"

    return "api"


def _file_sha256(path: str) -> str | None:
    if not path:
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _float_or_none(value):
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _int_or_none(value):
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _parse_c2pa_detailed(raw):
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
            return {"manifests": parsed} if isinstance(parsed, list) else {"raw": parsed}
        except Exception:
            return {"raw": raw, "credentials_found": True}
    return {} if raw is None else {"raw": raw, "credentials_found": True}


def _first_c2pa_manifest(store, active_id=None):
    candidates = []
    if isinstance(store, dict):
        if active_id and isinstance(store.get(active_id), dict):
            candidates.append(store[active_id])
        candidates.extend(v for v in store.values() if isinstance(v, dict))
    elif isinstance(store, list):
        candidates.extend(v for v in store if isinstance(v, dict))
    return candidates


_AI_DIGITAL_SOURCE_TYPES = {
    "trainedAlgorithmicMedia",
    "compositeWithTrainedAlgorithmicMedia",
    "algorithmicallyEnhanced",
    "softwareImage",
}


def _walk_c2pa(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_c2pa(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_c2pa(child)


def _c2pa_actions_and_types(detailed):
    """Collect c2pa.actions entries and declared digitalSourceType values."""
    actions, source_types = [], set()
    for node in _walk_c2pa(detailed):
        if not isinstance(node, dict):
            continue
        label = str(node.get("label") or "")
        if label not in ("c2pa.actions", "stds.actions", "c2pa.actions.v2"):
            continue
        data = node.get("data")
        if isinstance(data, dict) and isinstance(data.get("actions"), list):
            entries = data["actions"]
        elif isinstance(data, list):
            entries = data
        else:
            entries = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            action = entry.get("action")
            if isinstance(action, str) and action.strip():
                actions.append(action.strip())
            for key in ("digitalSourceType", "digital_source_type"):
                dst = entry.get(key)
                if isinstance(dst, str) and dst.strip():
                    source_types.add(dst.strip().rsplit("/", 1)[-1])
    for node in _walk_c2pa(detailed):
        if isinstance(node, dict):
            dst = node.get("digitalSourceType")
            if isinstance(dst, str) and dst.strip():
                source_types.add(dst.strip().rsplit("/", 1)[-1])
    return sorted(set(actions)), sorted(source_types)


def _claim_generator_name(info):
    if isinstance(info, str):
        return info.strip() or None
    if isinstance(info, dict):
        name = info.get("name")
        if isinstance(name, str) and name.strip():
            version = info.get("version")
            return f"{name.strip()}/{version}" if version else name.strip()
    if isinstance(info, list):
        for item in info:
            name = _claim_generator_name(item)
            if name:
                return name
    return None


def _claim_generator_from(value, depth=0):
    if depth > 5:
        return None
    if isinstance(value, dict):
        for key in ("claim_generator", "claimGenerator", "generator", "softwareAgent", "software_agent"):
            claim = value.get(key)
            if isinstance(claim, str) and claim.strip():
                return claim.strip()
        for key in ("claim_generator_info", "claimGeneratorInfo"):
            name = _claim_generator_name(value.get(key))
            if name:
                return name
        for child in value.values():
            claim = _claim_generator_from(child, depth + 1)
            if claim:
                return claim
    elif isinstance(value, list):
        for child in value:
            claim = _claim_generator_from(child, depth + 1)
            if claim:
                return claim
    return None


def _c2pa_origin(detailed):
    detailed = _parse_c2pa_detailed(detailed)
    if not detailed:
        return None

    direct = detailed.get("origin") or detailed.get("claim_generator") or detailed.get("claimGenerator")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    active = detailed.get("active_manifest") or detailed.get("activeManifest")
    active_id = active if isinstance(active, str) else None
    stores = [
        detailed.get("manifest_store"),
        detailed.get("manifestStore"),
        detailed.get("manifests"),
        detailed.get("manifest_list"),
    ]
    for store in stores:
        for manifest in _first_c2pa_manifest(store, active_id):
            claim = _claim_generator_from(manifest)
            if claim:
                return claim

    if isinstance(active, dict):
        claim = _claim_generator_from(active)
        if claim:
            return claim

    return _claim_generator_from(detailed)


_AI_PROVENANCE_SOURCES = {
    "OpenAI",
    "Google",
    "Google Gemini",
    "Google Imagen",
    "Google Veo",
    "Midjourney",
    "Adobe Firefly",
    "Stability AI",
    "Microsoft Designer",
    "Microsoft",
    "Meta",
    "TikTok",
    "Ideogram",
    "Leonardo AI",
    "Runway",
    "Black Forest Labs",
    "ByteDance",
}


def _friendly_c2pa_source(origin):
    if not origin:
        return None
    text = str(origin).lower()
    checks = (
        ("Gemini", "Google Gemini"),
        ("Imagen", "Google Imagen"),
        ("Veo", "Google Veo"),
        ("Google", "Google"),
        ("OpenAI", "OpenAI"),
        ("DALL", "OpenAI"),
        ("ChatGPT", "OpenAI"),
        ("Sora", "OpenAI"),
        ("Midjourney", "Midjourney"),
        ("Firefly", "Adobe Firefly"),
        ("Adobe", "Adobe"),
        ("Stable Diffusion", "Stability AI"),
        ("Stability", "Stability AI"),
        ("Meta", "Meta"),
        ("Microsoft Designer", "Microsoft Designer"),
        ("Bing", "Microsoft"),
        ("Canva", "Canva"),
        ("Ideogram", "Ideogram"),
        ("Leonardo", "Leonardo AI"),
        ("Runway", "Runway"),
        ("Flux", "Black Forest Labs"),
        ("TikTok", "TikTok"),
        ("ByteDance", "ByteDance"),
    )
    for needle, source in checks:
        if needle.lower() in text:
            return source
    return str(origin).strip()[:128] or None


def _c2pa_result_label(detailed):
    detailed = _parse_c2pa_detailed(detailed)
    if not isinstance(detailed, dict):
        return "no_credentials"
    if "credentials_found" in detailed:
        return "credentials_found" if detailed.get("credentials_found") else "no_credentials"

    manifest_store = detailed.get("manifest_store") or detailed.get("manifestStore") or {}
    manifests = detailed.get("manifests") or detailed.get("manifest_list") or []
    active = detailed.get("active_manifest") or detailed.get("activeManifest")
    if manifest_store or manifests or isinstance(active, dict) or _c2pa_origin(detailed):
        return "credentials_found"
    return "no_credentials"


def _record_analysis_result(analysis_type: str, image_path: str | None, result=None, error=None, file_mime=None):
    try:
        _ensure_analytics_schema()

        proba = result.get("proba") if isinstance(result, dict) else None
        confidence_real = confidence_ai = p_ai = None
        if isinstance(proba, (list, tuple)) and len(proba) >= 2:
            confidence_real = _float_or_none(proba[0])
            confidence_ai = _float_or_none(proba[1])
            p_ai = confidence_ai

        image_sha256 = None
        image_bytes = None
        if image_path and os.path.exists(image_path):
            image_sha256 = _file_sha256(image_path)
            image_bytes = os.path.getsize(image_path)

        ip = _get_client_ip()
        geo = _geo_lookup(ip)
        values = {
            "ts_utc": datetime.now(timezone.utc),
            "analysis_type": analysis_type,
            "endpoint": request.path or "",
            "channel": _client_channel(),
            "status": "failure" if error else "success",
            "result_label": (
                (result.get("label") or result.get("prediction")) if isinstance(result, dict) else None
            ),
            "result_band": result.get("band") if isinstance(result, dict) else None,
            "confidence_real": confidence_real,
            "confidence_ai": confidence_ai,
            "p_ai": _float_or_none(result.get("p_ai", p_ai)) if isinstance(result, dict) else p_ai,
            "backend": result.get("backend") if isinstance(result, dict) else None,
            "pred": _int_or_none(result.get("pred")) if isinstance(result, dict) else None,
            "uncertain": bool(result.get("uncertain")) if isinstance(result, dict) else None,
            "image_sha256": image_sha256,
            "image_bytes": image_bytes,
            "file_mime": file_mime,
            "ip": ip,
            "country": geo.get("country"),
            "region": geo.get("region"),
            "city": geo.get("city"),
            "api_key_id": int(getattr(g, "api_key_id", 0) or 0) or None,
            "user_sub": getattr(g, "user_sub", None),
            "user_email": getattr(g, "user_email", None),
            "user_name": getattr(g, "user_name", None),
            "provenance_source": result.get("provenance_source") if isinstance(result, dict) else None,
            "error": str(error)[:1000] if error else None,
        }

        columns = list(values.keys())
        if _DATABASE_URL:
            conn = _pg_conn()
            try:
                cur = conn.cursor()
                cur.execute(
                    f"INSERT INTO analysis_results ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))})",
                    tuple(values[c] for c in columns),
                )
                conn.commit()
            finally:
                conn.close()
        else:
            conn = _sqlite_conn()
            try:
                sqlite_values = values.copy()
                sqlite_values["ts_utc"] = sqlite_values["ts_utc"].isoformat()
                if sqlite_values["uncertain"] is not None:
                    sqlite_values["uncertain"] = int(sqlite_values["uncertain"])
                conn.execute(
                    f"INSERT INTO analysis_results ({', '.join(columns)}) VALUES ({', '.join(['?'] * len(columns))})",
                    tuple(sqlite_values[c] for c in columns),
                )
                conn.commit()
            finally:
                conn.close()
        if not error and analysis_type == "ai_detect":
            _increment_user_usage()
    except Exception as e:
        app.logger.warning("analysis_result_store_failed error=%s", type(e).__name__)


def _get_client_ip():
    # Prefer the original client IP provided by the edge proxy.
    xff = request.headers.get("X-Forwarded-For")
    if xff:
        ip = xff.split(",")[0].strip()
        return ip or None

    if request.access_route:
        return request.access_route[0]

    ip = get_remote_address()
    return ip or None


def _geo_lookup(ip):
    empty_geo = {"country": None, "region": None, "city": None}
    if not ip:
        return empty_geo

    try:
        if not ipaddress.ip_address(ip).is_global:
            return empty_geo
    except ValueError:
        return empty_geo

    now = time.time()
    cached = _geo_cache.get(ip)
    if cached:
        ttl = _GEO_CACHE_TTL_SECONDS if cached.get("ok") else _GEO_FAILURE_CACHE_TTL_SECONDS
        if now - cached["ts"] < ttl:
            return cached["geo"]

    geo = empty_geo.copy()
    ok = False
    try:
        import requests

        r = requests.get(f"https://ipapi.co/{ip}/json/", timeout=1.5)
        if not r.ok:
            app.logger.info("geo_lookup_failed status=%s", r.status_code)
        elif not r.headers.get("content-type", "").startswith("application/json"):
            app.logger.info("geo_lookup_failed reason=non_json_response")
        else:
            j = r.json()
            if j.get("error"):
                app.logger.info("geo_lookup_failed reason=%s", j.get("reason") or "provider_error")
            else:
                geo = {
                    "country": j.get("country_name") or j.get("country") or j.get("country_code"),
                    "region": j.get("region") or j.get("region_code"),
                    "city": j.get("city"),
                }
                ok = any(geo.values())
                if not ok:
                    app.logger.info("geo_lookup_failed reason=empty_response")
    except Exception as e:
        app.logger.info("geo_lookup_failed error=%s", type(e).__name__)

    _geo_cache[ip] = {"ts": now, "geo": geo, "ok": ok}
    return geo


@app.before_request
def _analytics_before_request():
    _ensure_analytics_schema()
    _maybe_cleanup_analytics()


@app.after_request
def _analytics_after_request(response):
    path = request.path or ""
    if path.startswith("/health") or path.startswith("/admin") or path.startswith("/privacy"):
        return response

    ip = _get_client_ip()
    status_code = int(getattr(response, "status_code", 0) or 0)
    geo = _geo_lookup(ip) if status_code < 400 else {"country": None, "region": None, "city": None}
    ts_dt = datetime.now(timezone.utc)

    try:
        if _DATABASE_URL:
            conn = _pg_conn()
            try:
                cur = conn.cursor()
                cur.execute(
                    """
                    INSERT INTO api_requests (ts_utc, ip, method, path, status_code, country, region, city, api_key_id)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        ts_dt,
                        ip,
                        request.method,
                        path,
                        int(getattr(response, "status_code", 0) or 0),
                        geo.get("country"),
                        geo.get("region"),
                        geo.get("city"),
                        int(getattr(g, "api_key_id", 0) or 0) or None,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        else:
            conn = _sqlite_conn()
            try:
                conn.execute(
                    """
                    INSERT INTO api_requests (ts_utc, ip, method, path, status_code, country, region, city, api_key_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts_dt.isoformat(),
                        ip,
                        request.method,
                        path,
                        int(getattr(response, "status_code", 0) or 0),
                        geo.get("country"),
                        geo.get("region"),
                        geo.get("city"),
                        int(getattr(g, "api_key_id", 0) or 0) or None,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
    except Exception:
        pass

    return response


@app.errorhandler(429)
def ratelimit_handler(e):
    headers = {}
    retry_after = getattr(e, "retry_after", None)
    if retry_after is not None:
        try:
            headers["Retry-After"] = str(int(retry_after))
        except Exception:
            pass

    return (jsonify({"error": "rate_limited"}), 429, headers)


@app.before_request
def _auth_before_request():
    path = request.path or ""

    if path.startswith("/admin"):
        guard = _admin_guard()
        if guard is not None:
            return guard
        return None

    if path.startswith("/health") or path.startswith("/privacy"):
        return None

    if path.startswith("/public/") or path.startswith("/auth/"):
        # Public endpoints (and the Google->JWT exchange endpoint) do not require API key / JWT.
        return None

    if path.startswith("/api/") or path == "/predict":
        # Prefer first-party JWT if present; fall back to API keys for backwards compatibility.
        jwt_payload = _verify_bearer_jwt()
        if jwt_payload is not None:
            g.user_sub = jwt_payload.get("sub")
            g.user_email = jwt_payload.get("email")
            g.user_name = jwt_payload.get("name")
            return None

        _ensure_auth_schema()
        api_key_id = _require_api_key()
        if not api_key_id:
            return jsonify({"error": "unauthorized"}), 401

    return None


def _ensure_auth_schema():
    global _auth_schema_ready
    if not _DATABASE_URL:
        return

    if _auth_schema_ready:
        return

    conn = _pg_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS plans (
              id BIGSERIAL PRIMARY KEY,
              code TEXT UNIQUE NOT NULL,
              daily_limit INTEGER NOT NULL,
              hourly_limit INTEGER NOT NULL,
              burst_per_second INTEGER NOT NULL,
              created_at TIMESTAMPTZ NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS api_keys (
              id BIGSERIAL PRIMARY KEY,
              key_prefix TEXT UNIQUE NOT NULL,
              key_hash TEXT NOT NULL,
              hmac_version SMALLINT NOT NULL DEFAULT 1,
              label TEXT,
              plan_id BIGINT NOT NULL REFERENCES plans(id),
              created_at TIMESTAMPTZ NOT NULL,
              revoked_at TIMESTAMPTZ,
              expires_at TIMESTAMPTZ
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS admin_audit (
              id BIGSERIAL PRIMARY KEY,
              ts_utc TIMESTAMPTZ NOT NULL,
              action TEXT NOT NULL,
              actor TEXT,
              ip TEXT,
              details_json TEXT
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_api_keys_plan_id ON api_keys(plan_id)")
        cur.execute("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS owner_email TEXT")
        cur.execute("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS request_id BIGINT")

        cur.execute("SELECT id FROM plans WHERE code = %s", ("free",))
        if cur.fetchone() is None:
            cur.execute(
                """
                INSERT INTO plans (code, daily_limit, hourly_limit, burst_per_second, created_at)
                VALUES (%s, %s, %s, %s, %s)
                """,
                ("free", 100, 20, 10, datetime.now(timezone.utc)),
            )
        cur.execute("SELECT id FROM plans WHERE code = %s", ("pro",))
        if cur.fetchone() is None:
            cur.execute(
                """
                INSERT INTO plans (code, daily_limit, hourly_limit, burst_per_second, created_at)
                VALUES (%s, %s, %s, %s, %s)
                """,
                ("pro", 10000, 600, 20, datetime.now(timezone.utc)),
            )

        conn.commit()
        _auth_schema_ready = True
    finally:
        conn.close()


def _html_escape(value):
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


@app.get("/admin/dashboard")
def admin_dashboard():
    _ensure_auth_schema()
    _ensure_analytics_schema()
    _ensure_usage_schema()
    _ensure_payments_schema()
    _ensure_feedback_schema()
    _ensure_consent_schema()
    _ensure_api_key_requests_schema()
    _ensure_eval_schema()
    if _DATABASE_URL:
        conn = _pg_conn()
        try:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM api_requests")
            total_requests = cur.fetchone()[0]
            cur.execute("SELECT COUNT(DISTINCT ip) FROM api_requests WHERE ip IS NOT NULL AND ip != ''")
            total_users = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM user_usage WHERE credits_paid > 0")
            paid_users = cur.fetchone()[0]
            cur.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT user_sub FROM user_usage WHERE user_sub IS NOT NULL
                    UNION
                    SELECT user_sub FROM analysis_results WHERE user_sub IS NOT NULL
                    UNION
                    SELECT user_sub FROM feedback WHERE user_sub IS NOT NULL
                    UNION
                    SELECT user_sub FROM user_consent WHERE user_sub IS NOT NULL
                ) t
                """
            )
            signed_in_users = cur.fetchone()[0]
            cur.execute(
                """
                SELECT COALESCE(country, 'Unknown') AS country, COUNT(*) AS c
                FROM api_requests
                GROUP BY COALESCE(country, 'Unknown')
                ORDER BY c DESC
                LIMIT 50
                """
            )
            by_country = [
                {"country": r[0], "c": r[1]}
                for r in cur.fetchall()
            ]
            cur.execute(
                """
                SELECT ts_utc, ip, method, path, status_code, COALESCE(country, 'Unknown') AS country
                FROM api_requests
                ORDER BY id DESC
                LIMIT 100
                """
            )
            recent = [
                {
                    "ts_utc": r[0].isoformat() if hasattr(r[0], "isoformat") else str(r[0]),
                    "ip": r[1],
                    "method": r[2],
                    "path": r[3],
                    "status_code": r[4],
                    "country": r[5],
                }
                for r in cur.fetchall()
            ]
            cur.execute(
                """
                SELECT MAX(u.email) AS email, MAX(u.name) AS name, MAX(u.last_ts) AS last_ts,
                       MAX(u.used) AS used, MAX(u.credits) AS credits,
                       (SELECT ar.country FROM analysis_results ar
                        WHERE ar.user_sub = u.user_sub AND ar.country IS NOT NULL AND ar.country != ''
                        ORDER BY ar.ts_utc DESC LIMIT 1) AS country
                FROM (
                    SELECT user_sub, user_email AS email, user_name AS name,
                           last_ts, analyses_used AS used, credits_paid AS credits
                    FROM user_usage
                    UNION ALL
                    SELECT user_sub, user_email, user_name, ts_utc, 0, 0
                    FROM analysis_results WHERE user_sub IS NOT NULL
                    UNION ALL
                    SELECT user_sub, user_email, NULL, ts_utc, 0, 0
                    FROM feedback WHERE user_sub IS NOT NULL
                    UNION ALL
                    SELECT user_sub, user_email, NULL, ts_utc, 0, 0
                    FROM user_consent WHERE user_sub IS NOT NULL
                ) u
                GROUP BY u.user_sub
                ORDER BY last_ts DESC
                LIMIT 200
                """
            )
            users_list = [
                {
                    "email": r[0], "name": r[1], "last_ts": r[2],
                    "used": r[3], "credits": r[4], "country": r[5] or "—",
                }
                for r in cur.fetchall()
            ]
            cur.execute(
                """
                SELECT analysis_type, COUNT(*) AS c
                FROM analysis_results
                GROUP BY analysis_type
                ORDER BY c DESC
                """
            )
            features = [{"feature": r[0], "c": r[1]} for r in cur.fetchall()]
            cur.execute(
                """
                SELECT channel, COUNT(*) AS c
                FROM analysis_results
                GROUP BY channel
                ORDER BY c DESC
                """
            )
            channels = [{"channel": r[0], "c": r[1]} for r in cur.fetchall()]
            cur.execute(
                """
                SELECT ts_utc, COALESCE(user_email, ip, 'anonymous') AS who, analysis_type,
                       channel, COALESCE(error, 'unknown error') AS error
                FROM analysis_results
                WHERE status = 'failure'
                ORDER BY ts_utc DESC
                LIMIT 100
                """
            )
            errors = [
                {
                    "ts_utc": r[0].isoformat() if hasattr(r[0], "isoformat") else str(r[0]),
                    "who": r[1], "type": r[2], "channel": r[3], "error": r[4],
                }
                for r in cur.fetchall()
            ]
            cur.execute("SELECT COUNT(*) FROM analysis_results WHERE status = 'failure'")
            total_errors = cur.fetchone()[0]
            cur.execute(
                """
                SELECT id, ts_utc, name, email, COALESCE(company, '') AS company,
                       COALESCE(use_case, '') AS use_case, status
                FROM api_key_requests
                ORDER BY id DESC
                LIMIT 100
                """
            )
            key_requests = [
                {
                    "id": r[0],
                    "ts_utc": r[1].isoformat() if hasattr(r[1], "isoformat") else str(r[1]),
                    "name": r[2], "email": r[3], "company": r[4], "use_case": r[5], "status": r[6],
                }
                for r in cur.fetchall()
            ]
            cur.execute(
                """
                SELECT ts_utc, agent, n_samples, accuracy_decided, real_fp_rate,
                       ai_recall, uncertain_share, errors, latency_p95_ms
                FROM eval_reports
                ORDER BY id DESC
                LIMIT 30
                """
            )
            eval_runs = [
                {
                    "ts_utc": r[0].isoformat() if hasattr(r[0], "isoformat") else str(r[0]),
                    "agent": r[1], "n": r[2], "acc": r[3], "real_fp": r[4],
                    "recall": r[5], "uncertain": r[6], "errors": r[7], "p95": r[8],
                }
                for r in cur.fetchall()
            ]
        finally:
            conn.close()
    else:
        conn = _sqlite_conn()
        try:
            total_requests = conn.execute("SELECT COUNT(*) AS c FROM api_requests").fetchone()["c"]
            total_users = conn.execute(
                "SELECT COUNT(DISTINCT ip) AS c FROM api_requests WHERE ip IS NOT NULL AND ip != ''"
            ).fetchone()["c"]
            paid_users = conn.execute("SELECT COUNT(*) AS c FROM user_usage WHERE credits_paid > 0").fetchone()["c"]
            signed_in_users = conn.execute(
                """
                SELECT COUNT(*) AS c FROM (
                    SELECT user_sub FROM user_usage WHERE user_sub IS NOT NULL
                    UNION
                    SELECT user_sub FROM analysis_results WHERE user_sub IS NOT NULL
                    UNION
                    SELECT user_sub FROM feedback WHERE user_sub IS NOT NULL
                    UNION
                    SELECT user_sub FROM user_consent WHERE user_sub IS NOT NULL
                ) t
                """
            ).fetchone()["c"]
            by_country = conn.execute(
                """
                SELECT COALESCE(country, 'Unknown') AS country, COUNT(*) AS c
                FROM api_requests
                GROUP BY COALESCE(country, 'Unknown')
                ORDER BY c DESC
                LIMIT 50
                """
            ).fetchall()
            recent = conn.execute(
                """
                SELECT ts_utc, ip, method, path, status_code, COALESCE(country, 'Unknown') AS country
                FROM api_requests
                ORDER BY id DESC
                LIMIT 100
                """
            ).fetchall()
            users_list = conn.execute(
                """
                SELECT MAX(u.email) AS email, MAX(u.name) AS name, MAX(u.last_ts) AS last_ts,
                       MAX(u.used) AS used, MAX(u.credits) AS credits,
                       COALESCE((SELECT ar.country FROM analysis_results ar
                        WHERE ar.user_sub = u.user_sub AND ar.country IS NOT NULL AND ar.country != ''
                        ORDER BY ar.ts_utc DESC LIMIT 1), '—') AS country
                FROM (
                    SELECT user_sub, user_email AS email, user_name AS name,
                           last_ts, analyses_used AS used, credits_paid AS credits
                    FROM user_usage
                    UNION ALL
                    SELECT user_sub, user_email, user_name, ts_utc, 0, 0
                    FROM analysis_results WHERE user_sub IS NOT NULL
                    UNION ALL
                    SELECT user_sub, user_email, NULL, ts_utc, 0, 0
                    FROM feedback WHERE user_sub IS NOT NULL
                    UNION ALL
                    SELECT user_sub, user_email, NULL, ts_utc, 0, 0
                    FROM user_consent WHERE user_sub IS NOT NULL
                ) u
                GROUP BY u.user_sub
                ORDER BY last_ts DESC
                LIMIT 200
                """
            ).fetchall()
            features = conn.execute(
                """
                SELECT analysis_type AS feature, COUNT(*) AS c
                FROM analysis_results
                GROUP BY analysis_type
                ORDER BY c DESC
                """
            ).fetchall()
            channels = conn.execute(
                """
                SELECT channel, COUNT(*) AS c
                FROM analysis_results
                GROUP BY channel
                ORDER BY c DESC
                """
            ).fetchall()
            errors = conn.execute(
                """
                SELECT ts_utc, COALESCE(user_email, ip, 'anonymous') AS who,
                       analysis_type AS type, channel,
                       COALESCE(error, 'unknown error') AS error
                FROM analysis_results
                WHERE status = 'failure'
                ORDER BY ts_utc DESC
                LIMIT 100
                """
            ).fetchall()
            total_errors = conn.execute("SELECT COUNT(*) AS c FROM analysis_results WHERE status = 'failure'").fetchone()["c"]
            key_requests = conn.execute(
                """
                SELECT id, ts_utc, name, email, COALESCE(company, '') AS company,
                       COALESCE(use_case, '') AS use_case, status
                FROM api_key_requests
                ORDER BY id DESC
                LIMIT 100
                """
            ).fetchall()
            eval_runs = conn.execute(
                """
                SELECT ts_utc, agent, n_samples, accuracy_decided, real_fp_rate,
                       ai_recall, uncertain_share, errors, latency_p95_ms
                FROM eval_reports
                ORDER BY id DESC
                LIMIT 30
                """
            ).fetchall()
        finally:
            conn.close()

    def _get(row, key):
        return row[key] if hasattr(row, "keys") else row.get(key)

    country_rows = "".join(
        [
            f"<tr><td>{(_get(r, 'country') or '')}</td><td style='text-align:right'>{_get(r, 'c')}</td></tr>"
            for r in by_country
        ]
    )
    recent_rows = "".join(
        [
            "<tr>"
            f"<td>{(_get(r, 'ts_utc') or '')}</td>"
            f"<td>{(_get(r, 'ip') or '')}</td>"
            f"<td>{(_get(r, 'method') or '')}</td>"
            f"<td>{(_get(r, 'path') or '')}</td>"
            f"<td style='text-align:right'>{(_get(r, 'status_code') or '')}</td>"
            f"<td>{(_get(r, 'country') or '')}</td>"
            "</tr>"
            for r in recent
        ]
    )
    esc = _html_escape
    user_rows = "".join(
        [
            "<tr>"
            f"<td>{esc(_get(r, 'name') or '')}</td>"
            f"<td>{esc(_get(r, 'email') or '')}</td>"
            f"<td>{esc(_get(r, 'country') or '')}</td>"
            f"<td>{esc(_get(r, 'last_ts') or '')}</td>"
            f"<td style='text-align:right'>{_get(r, 'used') or 0}</td>"
            f"<td style='text-align:right'>{_get(r, 'credits') or 0}</td>"
            "</tr>"
            for r in users_list
        ]
    ) or "<tr><td colspan='6' class='muted'>No signed-in users yet</td></tr>"
    feature_rows = "".join(
        [
            f"<tr><td>{esc(_get(r, 'feature') or '')}</td><td style='text-align:right'>{_get(r, 'c')}</td></tr>"
            for r in features
        ]
    ) or "<tr><td colspan='2' class='muted'>No analyses yet</td></tr>"
    channel_rows = "".join(
        [
            f"<tr><td>{esc(_get(r, 'channel') or '')}</td><td style='text-align:right'>{_get(r, 'c')}</td></tr>"
            for r in channels
        ]
    ) or "<tr><td colspan='2' class='muted'>No analyses yet</td></tr>"
    error_rows = "".join(
        [
            "<tr>"
            f"<td>{esc(_get(r, 'ts_utc') or '')}</td>"
            f"<td>{esc(_get(r, 'who') or '')}</td>"
            f"<td>{esc(_get(r, 'type') or '')}</td>"
            f"<td>{esc(_get(r, 'channel') or '')}</td>"
            f"<td>{esc(_get(r, 'error') or '')}</td>"
            "</tr>"
            for r in errors
        ]
    ) or "<tr><td colspan='5' class='muted'>No errors recorded</td></tr>"
    request_rows = "".join(
        [
            "<tr>"
            f"<td>{_get(r, 'id') or ''}</td>"
            f"<td>{esc(_get(r, 'ts_utc') or '')}</td>"
            f"<td>{esc(_get(r, 'name') or '')}</td>"
            f"<td>{esc(_get(r, 'email') or '')}</td>"
            f"<td>{esc(_get(r, 'company') or '')}</td>"
            f"<td>{esc(_get(r, 'use_case') or '')}</td>"
            f"<td>{esc(_get(r, 'status') or '')}</td>"
            "</tr>"
            for r in key_requests
        ]
    ) or "<tr><td colspan='7' class='muted'>No API key requests yet</td></tr>"
    def _pct(v):
        return f"{round(v * 100, 1)}%" if v is not None else "—"
    eval_rows = "".join(
        [
            "<tr>"
            f"<td>{esc(_get(r, 'ts_utc') or '')}</td>"
            f"<td>{esc(_get(r, 'agent') or '')}</td>"
            f"<td style='text-align:right'>{_get(r, 'n') or 0}</td>"
            f"<td style='text-align:right'>{_pct(_get(r, 'acc'))}</td>"
            f"<td style='text-align:right'>{_pct(_get(r, 'real_fp'))}</td>"
            f"<td style='text-align:right'>{_pct(_get(r, 'recall'))}</td>"
            f"<td style='text-align:right'>{_pct(_get(r, 'uncertain'))}</td>"
            f"<td style='text-align:right'>{_get(r, 'errors') or 0}</td>"
            f"<td style='text-align:right'>{_get(r, 'p95') or '—'}ms</td>"
            "</tr>"
            for r in eval_runs
        ]
    ) or "<tr><td colspan='9' class='muted'>No eval runs yet</td></tr>"

    html = f"""<!doctype html>
<html lang=\"en\">
  <head>
    <meta charset=\"utf-8\" />
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
    <title>API Usage Dashboard</title>
    <style>
      body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 24px; }}
      .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 16px; }}
      .card {{ border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px; }}
      .label {{ color: #6b7280; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; }}
      .value {{ font-size: 28px; font-weight: 700; margin-top: 6px; }}
      table {{ width: 100%; border-collapse: collapse; }}
      th, td {{ border-bottom: 1px solid #f0f0f0; padding: 8px; font-size: 13px; vertical-align: top; }}
      th {{ text-align: left; color: #374151; font-weight: 600; }}
      h2 {{ margin-top: 18px; margin-bottom: 10px; font-size: 16px; }}
      .muted {{ color: #6b7280; font-size: 12px; }}
    </style>
  </head>
  <body>
    <h1 style=\"margin:0 0 6px 0\">API Usage Dashboard</h1>
    <div class=\"muted\">Counts are derived from request logs collected by the API.</div>

    <div class=\"kpis\">
      <div class=\"card\"><div class=\"label\">Total requests</div><div class=\"value\">{total_requests}</div></div>
      <div class=\"card\"><div class=\"label\">Total users (unique IPs)</div><div class=\"value\">{total_users}</div></div>
      <div class=\"card\"><div class=\"label\">Signed-in users</div><div class=\"value\">{signed_in_users}</div></div>
      <div class=\"card\"><div class=\"label\">Paid users</div><div class=\"value\">{paid_users}</div></div>
      <div class=\"card\"><div class=\"label\">Failed analyses</div><div class=\"value\">{total_errors}</div></div>
    </div>

    <div class=\"card\" style=\"margin-bottom:12px\">
      <h2>API key requests</h2>
      <table>
        <thead><tr><th>ID</th><th>Time (UTC)</th><th>Name</th><th>Email</th><th>Company</th><th>Use case</th><th>Status</th></tr></thead>
        <tbody>
          {request_rows}
        </tbody>
      </table>
    </div>

    <div class=\"card\" style=\"margin-bottom:12px\">
      <h2>Eval runs (test agent, last 30)</h2>
      <table>
        <thead><tr><th>Time (UTC)</th><th>Agent</th><th style=\"text-align:right\">Samples</th><th style=\"text-align:right\">Accuracy</th><th style=\"text-align:right\">Real-FP</th><th style=\"text-align:right\">AI recall</th><th style=\"text-align:right\">Uncertain</th><th style=\"text-align:right\">Errors</th><th style=\"text-align:right\">p95</th></tr></thead>
        <tbody>
          {eval_rows}
        </tbody>
      </table>
    </div>

    <div class=\"card\" style=\"margin-bottom:12px\">
      <h2>Users</h2>
      <table>
        <thead><tr><th>Name</th><th>Email</th><th>Country</th><th>Last active (UTC)</th><th style=\"text-align:right\">Analyses</th><th style=\"text-align:right\">Paid credits</th></tr></thead>
        <tbody>
          {user_rows}
        </tbody>
      </table>
    </div>

    <div class=\"kpis\" style=\"grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); margin-bottom: 12px\">
      <div class=\"card\">
        <h2>Most used features</h2>
        <table>
          <thead><tr><th>Feature</th><th style=\"text-align:right\">Uses</th></tr></thead>
          <tbody>{feature_rows}</tbody>
        </table>
      </div>
      <div class=\"card\">
        <h2>Usage by channel</h2>
        <table>
          <thead><tr><th>Channel</th><th style=\"text-align:right\">Uses</th></tr></thead>
          <tbody>{channel_rows}</tbody>
        </table>
      </div>
    </div>

    <div class=\"card\" style=\"margin-bottom:12px\">
      <h2>Recent errors (last 100)</h2>
      <table>
        <thead><tr><th>Time (UTC)</th><th>User</th><th>Type</th><th>Channel</th><th>Error</th></tr></thead>
        <tbody>
          {error_rows}
        </tbody>
      </table>
    </div>

    <div class=\"card\">
      <h2>Requests by country (top 50)</h2>
      <table>
        <thead><tr><th>Country</th><th style=\"text-align:right\">Requests</th></tr></thead>
        <tbody>
          {country_rows}
        </tbody>
      </table>
    </div>

    <div class=\"card\" style=\"margin-top:12px\">
      <h2>Recent requests (last 100)</h2>
      <table>
        <thead><tr><th>Time (UTC)</th><th>IP</th><th>Method</th><th>Path</th><th style=\"text-align:right\">Status</th><th>Country</th></tr></thead>
        <tbody>
          {recent_rows}
        </tbody>
      </table>
    </div>
  </body>
</html>"""

    return html, 200, {"Content-Type": "text/html; charset=utf-8"}


@app.get("/admin/api-keys")
def admin_list_api_keys():
    _ensure_auth_schema()

    if not _DATABASE_URL:
        return jsonify({"status": "failure", "error": "DATABASE_URL not configured"}), 500

    conn = _pg_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT k.id, k.key_prefix, k.label, p.code, k.created_at, k.revoked_at, k.expires_at, k.owner_email, k.request_id
            FROM api_keys k
            JOIN plans p ON p.id = k.plan_id
            ORDER BY k.id DESC
            LIMIT 200
            """
        )
        rows = cur.fetchall()
        keys = [
            {
                "id": int(r[0]),
                "key_prefix": r[1],
                "label": r[2],
                "plan": r[3],
                "created_at": r[4].isoformat() if hasattr(r[4], "isoformat") else str(r[4]),
                "revoked_at": (r[5].isoformat() if (r[5] is not None and hasattr(r[5], "isoformat")) else (str(r[5]) if r[5] is not None else None)),
                "expires_at": (r[6].isoformat() if (r[6] is not None and hasattr(r[6], "isoformat")) else (str(r[6]) if r[6] is not None else None)),
                "owner_email": r[7],
                "request_id": r[8],
            }
            for r in rows
        ]
        _admin_audit("api_keys_list", {"count": len(keys)})
        return jsonify({"status": "success", "keys": keys})
    finally:
        conn.close()


@app.post("/admin/api-keys")
def admin_create_api_key():
    _ensure_auth_schema()

    if not _DATABASE_URL:
        return jsonify({"status": "failure", "error": "DATABASE_URL not configured"}), 500

    secret = _env_hmac_secret(1)
    if not secret:
        return jsonify({"status": "failure", "error": "API_KEY_HMAC_SECRET_V1 not configured"}), 500

    body = request.get_json(silent=True) or {}
    label = (body.get("label") or "").strip() or None
    plan_code = (body.get("plan") or "free").strip().lower()
    expires_at = body.get("expires_at")
    owner_email = (body.get("owner_email") or body.get("email") or "").strip().lower() or None
    request_id = body.get("request_id")
    if request_id is not None:
        try:
            request_id = int(request_id)
        except (TypeError, ValueError):
            return jsonify({"status": "failure", "error": "Invalid request_id"}), 400

    expires_dt = None
    if isinstance(expires_at, str) and expires_at.strip():
        try:
            expires_dt = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            if expires_dt.tzinfo is None:
                expires_dt = expires_dt.replace(tzinfo=timezone.utc)
        except Exception:
            return jsonify({"status": "failure", "error": "Invalid expires_at (use ISO8601)"}), 400

    # raw key is only returned once
    raw_key = f"mw_live_{secrets.token_urlsafe(32)}"
    prefix = _parse_api_key(raw_key)[0]
    key_hash = _hmac_sha256(secret, raw_key)

    conn = _pg_conn()
    try:
        cur = conn.cursor()
        cur.execute("SELECT id FROM plans WHERE code = %s", (plan_code,))
        prow = cur.fetchone()
        if not prow:
            return jsonify({"status": "failure", "error": "Unknown plan"}), 400
        plan_id = int(prow[0])

        if request_id is not None:
            _ensure_api_key_requests_schema()
            cur.execute("SELECT email, status FROM api_key_requests WHERE id = %s", (request_id,))
            req_row = cur.fetchone()
            if not req_row:
                return jsonify({"status": "failure", "error": "Unknown request_id"}), 400
            if not owner_email:
                owner_email = (req_row[0] or "").strip().lower() or None

        cur.execute(
            """
            INSERT INTO api_keys (key_prefix, key_hash, hmac_version, label, plan_id, created_at, revoked_at, expires_at, owner_email, request_id)
            VALUES (%s, %s, %s, %s, %s, %s, NULL, %s, %s, %s)
            RETURNING id
            """,
            (prefix, key_hash, 1, label, plan_id, datetime.now(timezone.utc), expires_dt, owner_email, request_id),
        )
        new_id = int(cur.fetchone()[0])
        if request_id is not None:
            cur.execute("UPDATE api_key_requests SET status = 'fulfilled' WHERE id = %s", (request_id,))
        conn.commit()
        _admin_audit("api_key_created", {"api_key_id": new_id, "plan": plan_code, "label": label, "expires_at": expires_at, "owner_email": owner_email, "request_id": request_id})
        return jsonify(
            {
                "status": "success",
                "api_key_id": new_id,
                "api_key": raw_key,
                "key_prefix": prefix,
                "plan": plan_code,
                "owner_email": owner_email,
                "request_id": request_id,
            }
        )
    finally:
        conn.close()


@app.post("/admin/api-keys/<int:api_key_id>/revoke")
def admin_revoke_api_key(api_key_id: int):
    _ensure_auth_schema()
    if not _DATABASE_URL:
        return jsonify({"status": "failure", "error": "DATABASE_URL not configured"}), 500

    conn = _pg_conn()
    try:
        cur = conn.cursor()
        cur.execute("UPDATE api_keys SET revoked_at = %s WHERE id = %s AND revoked_at IS NULL", (datetime.now(timezone.utc), api_key_id))
        conn.commit()
        _admin_audit("api_key_revoked", {"api_key_id": api_key_id})
        return jsonify({"status": "success"})
    finally:
        conn.close()


@app.post("/admin/api-keys/<int:api_key_id>/rotate")
def admin_rotate_api_key(api_key_id: int):
    """Rotate key atomically: create replacement and revoke old in a single DB transaction."""

    _ensure_auth_schema()
    if not _DATABASE_URL:
        return jsonify({"status": "failure", "error": "DATABASE_URL not configured"}), 500

    secret = _env_hmac_secret(1)
    if not secret:
        return jsonify({"status": "failure", "error": "API_KEY_HMAC_SECRET_V1 not configured"}), 500

    raw_key = f"mw_live_{secrets.token_urlsafe(32)}"
    prefix = _parse_api_key(raw_key)[0]
    key_hash = _hmac_sha256(secret, raw_key)

    conn = _pg_conn()
    try:
        cur = conn.cursor()
        try:
            cur.execute(
                """
                SELECT plan_id, label, revoked_at, expires_at, owner_email, request_id
                FROM api_keys
                WHERE id = %s
                FOR UPDATE
                """,
                (api_key_id,),
            )
            row = cur.fetchone()
            if not row:
                conn.rollback()
                return jsonify({"status": "failure", "error": "Not found"}), 404
            plan_id, label, revoked_at, expires_at, owner_email, request_id = row
            if revoked_at is not None:
                conn.rollback()
                return jsonify({"status": "failure", "error": "Already revoked"}), 400

            cur.execute(
                """
                INSERT INTO api_keys (key_prefix, key_hash, hmac_version, label, plan_id, created_at, revoked_at, expires_at, owner_email, request_id)
                VALUES (%s, %s, %s, %s, %s, %s, NULL, %s, %s, %s)
                RETURNING id
                """,
                (prefix, key_hash, 1, label, int(plan_id), datetime.now(timezone.utc), expires_at, owner_email, request_id),
            )
            new_id = int(cur.fetchone()[0])

            cur.execute("UPDATE api_keys SET revoked_at = %s WHERE id = %s", (datetime.now(timezone.utc), api_key_id))

            cur.execute(
                """
                INSERT INTO admin_audit (ts_utc, action, actor, ip, details_json)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    datetime.now(timezone.utc),
                    "api_key_rotated",
                    (request.headers.get("X-Admin-Actor") or ""),
                    _get_client_ip(),
                    json.dumps({"old_api_key_id": api_key_id, "new_api_key_id": new_id}),
                ),
            )

            conn.commit()
            return jsonify({"status": "success", "old_api_key_id": api_key_id, "new_api_key_id": new_id, "api_key": raw_key, "key_prefix": prefix})
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()


@app.get("/")
@app.get("/app")
@app.get("/app/")
def web_app_index():
    response = send_from_directory(_WEB_APP_DIR, "index.html", max_age=0)
    response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


@app.get("/app/<path:filename>")
def web_app_asset(filename: str):
    response = send_from_directory(_WEB_APP_DIR, filename, max_age=0)
    response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


@app.get("/history")
def history_page():
    response = send_from_directory(_WEB_APP_DIR, "history.html", max_age=0)
    response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


@app.get("/pricing")
def pricing_page():
    response = send_from_directory(_WEB_APP_DIR, "pricing.html", max_age=0)
    response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


@app.get("/developers")
def developers_page():
    response = send_from_directory(_WEB_APP_DIR, "developers.html", max_age=0)
    response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


@app.get("/openapi.json")
@limiter.exempt
def openapi_spec():
    response = send_from_directory(_WEB_APP_DIR, "openapi.json", max_age=0)
    response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


@app.get("/web-config")
def web_config():
    return jsonify({"google_client_id": _WEB_GOOGLE_CLIENT_ID})


@app.get("/health/model")
def api_health():
    return jsonify({"status": "ok", "embedding_stack": embedding_stack_status()})


_FEEDBACK_MAX_WORDS = 100


def _ensure_feedback_schema():
    if _DATABASE_URL:
        conn = _pg_conn()
        try:
            conn.cursor().execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                  id BIGSERIAL PRIMARY KEY,
                  ts_utc TIMESTAMPTZ NOT NULL,
                  channel TEXT,
                  user_sub TEXT,
                  user_email TEXT,
                  user_name TEXT,
                  api_key_id BIGINT,
                  filename TEXT,
                  result_label TEXT,
                  result_band TEXT,
                  feedback TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()
        return
    conn = _sqlite_conn()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              ts_utc TEXT NOT NULL,
              channel TEXT,
              user_sub TEXT,
              user_email TEXT,
              user_name TEXT,
              api_key_id INTEGER,
              filename TEXT,
              result_label TEXT,
              result_band TEXT,
              feedback TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def _record_feedback(channel, filename, result_label, result_band, text):
    vals = (
        datetime.now(timezone.utc).isoformat(),
        channel,
        getattr(g, "user_sub", None),
        getattr(g, "user_email", None),
        getattr(g, "user_name", None),
        getattr(g, "api_key_id", None),
        filename,
        result_label,
        result_band,
        text,
    )
    sql = (
        "INSERT INTO feedback (ts_utc, channel, user_sub, user_email, user_name,"
        " api_key_id, filename, result_label, result_band, feedback) VALUES (%s)"
        % ", ".join(["%s"] * 10 if _DATABASE_URL else ["?"] * 10)
    )
    conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
    try:
        (conn.cursor() if _DATABASE_URL else conn).execute(sql, vals)
        conn.commit()
    finally:
        conn.close()


@app.post("/api/feedback")
def api_feedback():
    data = request.get_json(silent=True) or {}
    text = str(data.get("feedback") or "").strip()
    if not text:
        return jsonify({"error": "feedback is required"}), 400
    if len(text.split()) > _FEEDBACK_MAX_WORDS:
        return jsonify({"error": "feedback must be 100 words or fewer"}), 400
    try:
        _ensure_feedback_schema()
        _record_feedback(
            str(data.get("channel") or "web_app")[:32],
            str(data.get("filename") or "")[:255],
            str(data.get("result_label") or "")[:64],
            str(data.get("result_band") or "")[:64],
            text[:4000],
        )
        return jsonify({"status": "ok", "message": "Thank you for the feedback!"})
    except Exception as e:
        logging.warning("feedback_record_failed %s: %s", type(e).__name__, e)
        return jsonify({"error": "feedback could not be saved"}), 500


@app.get("/api/my-analyses")
def my_analyses():
    _ensure_analytics_schema()

    user_sub = getattr(g, "user_sub", None)
    api_key_id = getattr(g, "api_key_id", None)
    if not user_sub and not api_key_id:
        return jsonify({"status": "failure", "error": "Authentication required"}), 401

    try:
        limit = max(1, min(int(request.args.get("limit", 100)), 500))
    except ValueError:
        limit = 100

    fields = [
        "id",
        "ts_utc",
        "analysis_type",
        "endpoint",
        "channel",
        "status",
        "result_label",
        "result_band",
        "p_ai",
        "backend",
        "provenance_source",
        "image_sha256",
        "image_bytes",
        "file_mime",
        "error",
    ]
    clauses = []
    params = []
    placeholder = "%s" if _DATABASE_URL else "?"

    if user_sub:
        clauses.append(f"user_sub = {placeholder}")
        params.append(user_sub)
    else:
        clauses.append(f"api_key_id = {placeholder}")
        params.append(api_key_id)

    start = (request.args.get("start") or request.args.get("from") or "").strip()
    end = (request.args.get("end") or request.args.get("to") or "").strip()
    analysis_type = (request.args.get("analysis_type") or "").strip()
    if start:
        clauses.append(f"ts_utc >= {placeholder}")
        params.append(start)
    if end:
        clauses.append(f"ts_utc <= {placeholder}")
        params.append(end)
    if analysis_type:
        clauses.append(f"analysis_type = {placeholder}")
        params.append(analysis_type)

    sql = (
        f"SELECT {', '.join(fields)} FROM analysis_results "
        f"WHERE {' AND '.join(clauses)} ORDER BY ts_utc DESC, id DESC LIMIT {limit}"
    )

    try:
        if _DATABASE_URL:
            conn = _pg_conn()
            try:
                cur = conn.cursor()
                cur.execute(sql, tuple(params))
                rows = [dict(zip(fields, row)) for row in cur.fetchall()]
            finally:
                conn.close()
        else:
            conn = _sqlite_conn()
            try:
                rows = [dict(row) for row in conn.execute(sql, tuple(params)).fetchall()]
            finally:
                conn.close()
    except Exception as e:
        return jsonify({"status": "failure", "error": f"Could not load analyses: {str(e)}"}), 500

    for row in rows:
        ts = row.get("ts_utc")
        row["ts_utc"] = ts.isoformat() if hasattr(ts, "isoformat") else str(ts) if ts is not None else None
        if row.get("image_sha256"):
            row["image_sha256"] = row["image_sha256"][:16]

    return jsonify(
        {
            "status": "success",
            "user": {
                "sub": user_sub,
                "email": getattr(g, "user_email", None),
                "name": getattr(g, "user_name", None),
                "api_key_id": api_key_id,
            },
            "analyses": rows,
        }
    )


@app.get("/privacy")
def privacy_policy():
    html = """<!doctype html>
<html lang=\"en\">
  <head>
    <meta charset=\"utf-8\" />
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
    <title>Privacy Policy — Truthlens</title>
    <style>
      body { font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 24px; max-width: 900px; }
      h1 { margin: 0 0 8px 0; }
      h2 { margin-top: 18px; font-size: 16px; }
      p, li { line-height: 1.5; }
      .muted { color: #6b7280; font-size: 12px; }
      code { background: #f3f4f6; padding: 2px 4px; border-radius: 4px; }
      .brand { align-items: baseline; display: flex; gap: 8px; margin-bottom: 14px; }
      .brand-name { color: #0b3d91; font-size: 22px; font-weight: 800; letter-spacing: -0.02em; }
      .brand-sub { color: #6b7280; font-size: 12px; font-weight: 500; }
      .back { display: inline-block; margin-bottom: 14px; text-decoration: none; }
    </style>
  </head>
  <body>
    <div class=\"brand\"><span class=\"brand-name\">Truthlens</span><span class=\"brand-sub\">by Trutyam</span></div>
    <a class=\"back\" href=\"/\">&larr; Back to Truthlens</a>
    <h1>Privacy Policy</h1>
    <div class=\"muted\">Last updated: """ + datetime.now(timezone.utc).date().isoformat() + """</div>

    <h2>What data we collect</h2>
    <ul>
      <li>IP address</li>
      <li>Request metadata (timestamp, endpoint path, HTTP method, status code)</li>
      <li>Analysis metadata (analysis type, result band, provenance source, client channel, file type/size, image hash)</li>
      <li>Signed-in account identifier, email, and name, when a user signs in with Google</li>
      <li>Approximate location derived from IP (country/region/city), when available</li>
      <li>User-submitted feedback text you send through result cards</li>
      <li>Usage and billing counters (analyses used, credits purchased)</li>
      <li>Your email-contact preference for product feedback, if you sign in</li>
    </ul>

    <h2>Why we collect it</h2>
    <ul>
      <li>Rate limiting</li>
      <li>Abuse prevention</li>
      <li>Usage analytics (e.g., total usage and usage by geography)</li>
      <li>Free-tier and paid-credit accounting</li>
      <li>Product feedback — with your consent only</li>
    </ul>

    <h2>Email contact consent</h2>
    <p>
      When you sign in with Google, we may ask whether you allow us to contact your email address <strong>only</strong> for product feedback about this app. We never use your email for marketing. You can decline — the app works identically either way. We re-ask if your last answer is older than <strong>365 days</strong>.
    </p>

    <h2>Payments</h2>
    <p>
      Purchases are processed by Razorpay. We store your order ID, payment ID, amount, and image count to credit your account; card/UPI/bank details are handled entirely by Razorpay and never reach our servers.
    </p>

    <h2>Data retention</h2>
    <p>
      We retain anonymous analytics data for up to <strong>30 days</strong>. Signed-in and API-key analysis history is retained for up to <strong>365 days</strong> so users can view their dashboard on return visits. Billing usage counters and payment records are kept for accounting purposes.
    </p>

    <h2>Contact</h2>
    <p>
      If you have questions about this policy, please contact the service owner.
    </p>
  </body>
</html>"""

    return html, 200, {"Content-Type": "text/html; charset=utf-8"}


@app.get("/health")
@limiter.exempt
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
@limiter.limit(_API_IP_SAFETY_LIMIT, key_func=get_remote_address)
@limiter.limit(_plan_limit_string, key_func=_plan_limit_key)
def predict():
    if "file" not in request.files:
        return jsonify({"error": "Missing multipart form field 'file'"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400

    model_path = request.args.get("model_path", DEFAULT_MODEL_PATH)

    suffix = os.path.splitext(f.filename)[1] or ".jpg"
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            f.save(tmp_path)

        result = predict_image(tmp_path, model_path=model_path)
        _record_analysis_result("ai_detect", tmp_path, result=result, file_mime=f.mimetype)
        return jsonify(result)
    except Exception as e:
        _record_analysis_result("ai_detect", tmp_path, error=e, file_mime=f.mimetype)
        raise
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/api/c2pa")
@limiter.limit(_API_IP_SAFETY_LIMIT, key_func=get_remote_address)
@limiter.limit(_plan_limit_string, key_func=_plan_limit_key)
def api_c2pa():
    return _handle_c2pa_request()


@app.post("/public/c2pa")
@limiter.limit(_PUBLIC_C2PA_IP_LIMIT, key_func=get_remote_address)
def public_c2pa():
    return _handle_c2pa_request()


@app.post("/public/api-key-request")
@limiter.limit(_PUBLIC_REQUEST_LIMIT, key_func=get_remote_address)
def public_api_key_request():
    _ensure_api_key_requests_schema()
    body = request.get_json(silent=True) or {}
    name = (body.get("name") or "").strip()[:200]
    email = (body.get("email") or "").strip().lower()[:320]
    company = (body.get("company") or "").strip()[:200]
    use_case = (body.get("use_case") or "").strip()[:2000]
    if not name or not _EMAIL_RE.match(email):
        return jsonify({"status": "failure", "error": "Name and a valid email are required"}), 400

    ph = "%s" if _DATABASE_URL else "?"
    conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
    try:
        (conn.cursor() if _DATABASE_URL else conn).execute(
            f"INSERT INTO api_key_requests (ts_utc, name, email, company, use_case, ip, status) "
            f"VALUES ({ph},{ph},{ph},{ph},{ph},{ph},'pending')",
            (
                datetime.now(timezone.utc).isoformat(),
                name,
                email,
                company or None,
                use_case or None,
                get_remote_address(),
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return jsonify({"status": "success"})


_FREE_ANALYSIS_LIMIT = int(os.getenv("FREE_ANALYSIS_LIMIT", "5"))
_QUOTA_ENFORCED = os.getenv("QUOTA_ENFORCED", "").strip().lower() in ("1", "true", "yes")
_QUOTA_EXEMPT_EMAILS = {e.strip().lower() for e in os.getenv("QUOTA_EXEMPT_EMAILS", "").split(",") if e.strip()}
_PRICE_PER_IMAGE_INR = float(os.getenv("PRICE_PER_IMAGE_INR", "10"))
_PRICE_PER_IMAGE_USD = float(os.getenv("PRICE_PER_IMAGE_USD", "0.50"))


_INDIA_TZ = {"asia/kolkata", "asia/calcutta"}


def _user_pricing(tz=None):
    tz_india = str(tz or "").strip().lower() in _INDIA_TZ
    country = ((_geo_lookup(_get_client_ip()) or {}).get("country") or "").strip().lower()
    if tz_india or country in ("india", "in"):
        return {
            "currency": "INR",
            "price_per_image": _PRICE_PER_IMAGE_INR,
            "price_label": f"₹{_PRICE_PER_IMAGE_INR:g}/image",
        }
    return {
        "currency": "USD",
        "price_per_image": _PRICE_PER_IMAGE_USD,
        "price_label": f"${_PRICE_PER_IMAGE_USD:.2f}/image",
    }


def _ensure_usage_schema():
    if _DATABASE_URL:
        conn = _pg_conn()
        try:
            conn.cursor().execute(
                """
                CREATE TABLE IF NOT EXISTS user_usage (
                  user_sub TEXT PRIMARY KEY,
                  user_email TEXT,
                  user_name TEXT,
                  analyses_used BIGINT NOT NULL DEFAULT 0,
                  credits_paid BIGINT NOT NULL DEFAULT 0,
                  first_ts TIMESTAMPTZ,
                  last_ts TIMESTAMPTZ
                )
                """
            )
            conn.cursor().execute("ALTER TABLE user_usage ADD COLUMN IF NOT EXISTS credits_paid BIGINT NOT NULL DEFAULT 0")
            conn.commit()
        finally:
            conn.close()
        return
    conn = _sqlite_conn()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_usage (
              user_sub TEXT PRIMARY KEY,
              user_email TEXT,
              user_name TEXT,
              analyses_used INTEGER NOT NULL DEFAULT 0,
              credits_paid INTEGER NOT NULL DEFAULT 0,
              first_ts TEXT,
              last_ts TEXT
            )
            """
        )
        try:
            conn.execute("ALTER TABLE user_usage ADD COLUMN credits_paid INTEGER NOT NULL DEFAULT 0")
        except sqlite3.OperationalError:
            pass  # column already exists
        conn.commit()
    finally:
        conn.close()


def _user_usage_count(user_sub):
    return _user_usage_row(user_sub)[0]


def _user_usage_row(user_sub):
    """(analyses_used, credits_paid) for a user. Seeds from analysis_results
    once (migration for users who analyzed before this table existed)."""
    _ensure_usage_schema()
    _ensure_analytics_schema()
    ph = "%s" if _DATABASE_URL else "?"
    conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
    try:
        cur = conn.cursor() if _DATABASE_URL else conn
        cur.execute(f"SELECT analyses_used, credits_paid FROM user_usage WHERE user_sub={ph}", (user_sub,))
        row = cur.fetchone()
        if row:
            return int(row[0]), int(row[1] or 0)
        used = _count_user_analyses(user_sub)
        now = datetime.now(timezone.utc).isoformat()
        cur.execute(
            f"INSERT INTO user_usage (user_sub, user_email, user_name, analyses_used, first_ts, last_ts) "
            f"VALUES ({ph},{ph},{ph},{ph},{ph},{ph})",
            (user_sub, getattr(g, "user_email", None), getattr(g, "user_name", None), used, now, now),
        )
        conn.commit()
        return used, 0
    finally:
        conn.close()


def _increment_user_usage():
    user_sub = getattr(g, "user_sub", None)
    if not user_sub:
        return
    try:
        _ensure_usage_schema()
        now = datetime.now(timezone.utc).isoformat()
        email, name = getattr(g, "user_email", None), getattr(g, "user_name", None)
        conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
        try:
            cur = conn.cursor() if _DATABASE_URL else conn
            cur.execute(
                (
                    "INSERT INTO user_usage (user_sub, user_email, user_name, analyses_used, first_ts, last_ts) "
                    "VALUES ({0},{0},{0},1,{0},{0}) "
                    "ON CONFLICT (user_sub) DO UPDATE SET "
                    "analyses_used=user_usage.analyses_used+1, "
                    "user_email=COALESCE({1}.user_email, user_usage.user_email), "
                    "user_name=COALESCE({1}.user_name, user_usage.user_name), "
                    "last_ts={1}.last_ts"
                ).format(
                    "%s" if _DATABASE_URL else "?",
                    "EXCLUDED" if _DATABASE_URL else "excluded",
                ),
                (user_sub, email, name, now, now),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        app.logger.warning("usage_increment_failed", exc_info=True)


def _count_user_analyses(user_sub):
    ph = "%s" if _DATABASE_URL else "?"
    conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
    try:
        cur = conn.cursor() if _DATABASE_URL else conn
        cur.execute(
            f"SELECT COUNT(*) FROM analysis_results "
            f"WHERE user_sub={ph} AND analysis_type='ai_detect' AND status='success'",
            (user_sub,),
        )
        return int((cur.fetchone() or [0])[0])
    finally:
        conn.close()


def _free_quota_gate():
    """402 response when a signed-in user has exhausted the free tier.
    API-key plans are unaffected (they already carry plan limits)."""
    if not _QUOTA_ENFORCED:
        return None
    if getattr(g, "api_key_id", None) or not getattr(g, "user_sub", None):
        return None
    if (getattr(g, "user_email", None) or "").strip().lower() in _QUOTA_EXEMPT_EMAILS:
        return None
    try:
        used, credits = _user_usage_row(g.user_sub)
    except Exception as e:
        logging.warning("quota_count_failed %s: %s", type(e).__name__, e)
        return None
    allowance = _FREE_ANALYSIS_LIMIT + credits
    if used < allowance:
        return None
    return jsonify({
        "error": "free_quota_exhausted",
        "used": used,
        "free_limit": _FREE_ANALYSIS_LIMIT,
        "credits_paid": credits,
        "allowance": allowance,
        "pricing_url": "/pricing",
        **_user_pricing(request.headers.get("X-Client-TZ") or request.form.get("tz")),
    }), 402


@app.post("/api/eval-report")
@limiter.limit(_API_IP_SAFETY_LIMIT, key_func=get_remote_address)
def api_eval_report():
    _ensure_eval_schema()
    body = request.get_json(silent=True) or {}
    overall = body.get("overall") or {}
    details = json.dumps(body)[:200_000]

    ph = "%s" if _DATABASE_URL else "?"
    conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
    try:
        (conn.cursor() if _DATABASE_URL else conn).execute(
            f"INSERT INTO eval_reports (ts_utc, agent, api_url, n_samples, accuracy_decided, accuracy_all, "
            f"real_fp_rate, ai_recall, uncertain_share, errors, latency_p95_ms, details_json) "
            f"VALUES ({ph},{ph},{ph},{ph},{ph},{ph},{ph},{ph},{ph},{ph},{ph},{ph})",
            (
                datetime.now(timezone.utc).isoformat(),
                (body.get("agent") or "").strip()[:200] or None,
                (body.get("api_url") or "").strip()[:300] or None,
                _int_or_none(overall.get("n")),
                _float_or_none(overall.get("accuracy_decided")),
                _float_or_none(overall.get("accuracy_all")),
                _float_or_none(overall.get("real_fp_rate")),
                _float_or_none(overall.get("ai_recall")),
                _float_or_none(overall.get("uncertain_share")),
                _int_or_none(overall.get("errors")),
                _int_or_none(overall.get("latency_p95_ms")),
                details,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return jsonify({"status": "success"})


@app.get("/api/usage")
def api_usage():
    if getattr(g, "api_key_id", None) or not getattr(g, "user_sub", None):
        return jsonify({"plan": "api_key", "free_limit": None, "used": None})
    exempt = not _QUOTA_ENFORCED or (getattr(g, "user_email", None) or "").strip().lower() in _QUOTA_EXEMPT_EMAILS
    try:
        used, credits = _user_usage_row(g.user_sub)
    except Exception:
        used, credits = None, 0
    allowance = _FREE_ANALYSIS_LIMIT + credits
    return jsonify({
        "plan": "unlimited" if exempt else ("quota_exhausted" if used is not None and used >= allowance else "free"),
        "free_limit": _FREE_ANALYSIS_LIMIT,
        "used": used,
        "credits_paid": credits,
        "allowance": allowance,
        "remaining": max(0, allowance - used) if used is not None else None,
        "payments_enabled": bool(_RAZORPAY_KEY_ID and _RAZORPAY_KEY_SECRET),
        **_user_pricing(request.args.get("tz") or request.headers.get("X-Client-TZ")),
    })


_RAZORPAY_KEY_ID = os.getenv("RAZORPAY_KEY_ID", "")
_RAZORPAY_KEY_SECRET = os.getenv("RAZORPAY_KEY_SECRET", "")
_RAZORPAY_WEBHOOK_SECRET = os.getenv("RAZORPAY_WEBHOOK_SECRET", "")
_RAZORPAY_API = "https://api.razorpay.com/v1"


def _ensure_payments_schema():
    ddl_pg = """
        CREATE TABLE IF NOT EXISTS payments (
          order_id TEXT PRIMARY KEY,
          payment_id TEXT,
          user_sub TEXT NOT NULL,
          user_email TEXT,
          images INTEGER NOT NULL,
          amount_paise BIGINT NOT NULL,
          currency TEXT NOT NULL,
          status TEXT NOT NULL,
          ts_utc TIMESTAMPTZ NOT NULL
        )
        """
    ddl_lite = ddl_pg.replace("TIMESTAMPTZ", "TEXT").replace("BIGINT", "INTEGER")
    conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
    try:
        (conn.cursor() if _DATABASE_URL else conn).execute(ddl_pg if _DATABASE_URL else ddl_lite)
        conn.commit()
    finally:
        conn.close()


def _mark_payment_paid(order_id, payment_id):
    """Credits a paid order to the owner's usage row. Idempotent."""
    _ensure_payments_schema()
    _ensure_usage_schema()
    ph = "%s" if _DATABASE_URL else "?"
    conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
    try:
        cur = conn.cursor() if _DATABASE_URL else conn
        cur.execute(f"SELECT user_sub, user_email, images, status FROM payments WHERE order_id={ph}", (order_id,))
        row = cur.fetchone()
        if not row or row[3] == "paid":
            return False
        cur.execute(
            f"UPDATE payments SET status='paid', payment_id={ph} WHERE order_id={ph}",
            (payment_id, order_id),
        )
        user_sub, email, images = row[0], row[1], int(row[2])
        cur.execute(
            f"INSERT INTO user_usage (user_sub, user_email, analyses_used, credits_paid, first_ts, last_ts) "
            f"VALUES ({ph},{ph},0,{ph},{ph},{ph}) "
            f"ON CONFLICT (user_sub) DO UPDATE SET credits_paid=user_usage.credits_paid+{int(images)}",
            (user_sub, email, images, datetime.now(timezone.utc).isoformat(), datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        return True
    finally:
        conn.close()


@app.post("/api/payments/order")
def create_payment_order():
    if not (_RAZORPAY_KEY_ID and _RAZORPAY_KEY_SECRET):
        return jsonify({"error": "payments_not_configured"}), 503
    user_sub = getattr(g, "user_sub", None)
    if not user_sub:
        return jsonify({"error": "sign_in_required"}), 401
    data = request.get_json(silent=True) or {}
    try:
        images = int(data.get("images") or 0)
    except (TypeError, ValueError):
        images = 0
    if images < 1 or images > 10000:
        return jsonify({"error": "images must be between 1 and 10000"}), 400
    amount_paise = int(round(_PRICE_PER_IMAGE_INR * 100)) * images
    try:
        r = requests.post(
            f"{_RAZORPAY_API}/orders",
            auth=(_RAZORPAY_KEY_ID, _RAZORPAY_KEY_SECRET),
            json={
                "amount": amount_paise,
                "currency": "INR",
                "receipt": f"{user_sub[:20]}:{int(time.time())}",
            },
            timeout=10,
        )
    except Exception as e:
        logging.warning("razorpay_order_failed %s: %s", type(e).__name__, e)
        return jsonify({"error": "payment gateway unreachable"}), 502
    if not r.ok:
        logging.warning("razorpay_order_rejected status=%s body=%s", r.status_code, r.text[:300])
        return jsonify({"error": "payment order rejected"}), 502
    order = r.json()
    _ensure_payments_schema()
    conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
    try:
        ph = "%s" if _DATABASE_URL else "?"
        (conn.cursor() if _DATABASE_URL else conn).execute(
            f"INSERT INTO payments (order_id, user_sub, user_email, images, amount_paise, currency, status, ts_utc) "
            f"VALUES ({ph},{ph},{ph},{ph},{ph},{ph},'created',{ph})",
            (order["id"], user_sub, getattr(g, "user_email", None), images,
             amount_paise, "INR", datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    finally:
        conn.close()
    return jsonify({
        "status": "ok",
        "order_id": order["id"],
        "key_id": _RAZORPAY_KEY_ID,
        "amount_paise": amount_paise,
        "currency": "INR",
        "images": images,
        "user_email": getattr(g, "user_email", None),
    })


@app.post("/api/payments/verify")
def verify_payment():
    if not (_RAZORPAY_KEY_ID and _RAZORPAY_KEY_SECRET):
        return jsonify({"error": "payments_not_configured"}), 503
    if not getattr(g, "user_sub", None):
        return jsonify({"error": "sign_in_required"}), 401
    data = request.get_json(silent=True) or {}
    order_id = str(data.get("order_id") or "")
    payment_id = str(data.get("payment_id") or "")
    signature = str(data.get("signature") or "")
    expected = hmac.new(
        _RAZORPAY_KEY_SECRET.encode(),
        f"{order_id}|{payment_id}".encode(),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected, signature):
        return jsonify({"error": "invalid_signature"}), 400
    _mark_payment_paid(order_id, payment_id)
    used, credits = _user_usage_row(g.user_sub)
    return jsonify({"status": "ok", "credits_paid": credits, "remaining": max(0, _FREE_ANALYSIS_LIMIT + credits - used)})


@app.post("/public/payments/webhook")
def payments_webhook():
    body = request.get_data()
    if _RAZORPAY_WEBHOOK_SECRET:
        expected = hmac.new(
            _RAZORPAY_WEBHOOK_SECRET.encode(), body, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected, request.headers.get("X-Razorpay-Signature", "")):
            return jsonify({"error": "invalid_signature"}), 400
    try:
        event = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "bad_payload"}), 400
    if (event or {}).get("event") == "payment.captured":
        entity = (((event.get("payload") or {}).get("payment") or {}).get("entity") or {})
        order_id, payment_id = entity.get("order_id"), entity.get("id")
        if order_id and payment_id:
            try:
                _mark_payment_paid(order_id, payment_id)
            except Exception:
                logging.warning("webhook_credit_failed", exc_info=True)
    return jsonify({"status": "ok"})


_CONSENT_VALID_DAYS = int(os.getenv("CONSENT_VALID_DAYS", "365"))


def _ensure_consent_schema():
    ddl_pg = """
        CREATE TABLE IF NOT EXISTS user_consent (
          user_sub TEXT PRIMARY KEY,
          user_email TEXT,
          consent BOOLEAN NOT NULL,
          ts_utc TIMESTAMPTZ NOT NULL
        )
        """
    ddl_lite = """
        CREATE TABLE IF NOT EXISTS user_consent (
          user_sub TEXT PRIMARY KEY,
          user_email TEXT,
          consent INTEGER NOT NULL,
          ts_utc TEXT NOT NULL
        )
        """
    conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
    try:
        (conn.cursor() if _DATABASE_URL else conn).execute(ddl_pg if _DATABASE_URL else ddl_lite)
        conn.commit()
    finally:
        conn.close()


def _consent_record(user_sub):
    _ensure_consent_schema()
    ph = "%s" if _DATABASE_URL else "?"
    conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
    try:
        cur = conn.cursor() if _DATABASE_URL else conn
        cur.execute(f"SELECT consent, ts_utc FROM user_consent WHERE user_sub={ph}", (user_sub,))
        row = cur.fetchone()
        if not row:
            return None
        ts = row[1]
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return {"consent": bool(row[0]), "ts_utc": ts}
    finally:
        conn.close()


@app.get("/api/consent")
def get_consent():
    if getattr(g, "api_key_id", None) or not getattr(g, "user_sub", None):
        return jsonify({"needs_consent": False})
    try:
        rec = _consent_record(g.user_sub)
    except Exception as e:
        logging.warning("consent_read_failed %s: %s", type(e).__name__, e)
        return jsonify({"needs_consent": True, "consent": None})
    stale = rec is None or (
        datetime.now(timezone.utc) - rec["ts_utc"] > timedelta(days=_CONSENT_VALID_DAYS)
    )
    return jsonify({"needs_consent": stale, "consent": rec["consent"] if rec else None})


@app.post("/api/consent")
def post_consent():
    user_sub = getattr(g, "user_sub", None)
    if not user_sub:
        return jsonify({"error": "sign_in_required"}), 401
    data = request.get_json(silent=True) or {}
    if not isinstance(data.get("consent"), bool):
        return jsonify({"error": "consent must be true or false"}), 400
    consent = bool(data["consent"])
    _ensure_consent_schema()
    now = datetime.now(timezone.utc)
    ph = "%s" if _DATABASE_URL else "?"
    conn = _pg_conn() if _DATABASE_URL else _sqlite_conn()
    try:
        cur = conn.cursor() if _DATABASE_URL else conn
        cur.execute(
            f"INSERT INTO user_consent (user_sub, user_email, consent, ts_utc) "
            f"VALUES ({ph},{ph},{ph},{ph}) "
            f"ON CONFLICT (user_sub) DO UPDATE SET consent={'EXCLUDED' if _DATABASE_URL else 'excluded'}.consent, "
            f"user_email={'EXCLUDED' if _DATABASE_URL else 'excluded'}.user_email, "
            f"ts_utc={'EXCLUDED' if _DATABASE_URL else 'excluded'}.ts_utc",
            (user_sub, getattr(g, "user_email", None),
             consent if _DATABASE_URL else int(consent),
             now if _DATABASE_URL else now.isoformat()),
        )
        conn.commit()
    finally:
        conn.close()
    return jsonify({"status": "ok", "consent": consent})


@app.get("/public/pricing")
def public_pricing():
    return jsonify({
        "free_limit": _FREE_ANALYSIS_LIMIT,
        **_user_pricing(request.args.get("tz") or request.headers.get("X-Client-TZ")),
    })


@app.post("/api/ai-detect")
@limiter.limit(_API_IP_SAFETY_LIMIT, key_func=get_remote_address)
@limiter.limit(_plan_limit_string, key_func=_plan_limit_key)
def api_ai_detect():
    gate = _free_quota_gate()
    if gate is not None:
        return gate
    if "file" not in request.files:
        return jsonify({"error": "No file part", "status": "failure"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "No selected file", "status": "failure"}), 400

    model_path = request.args.get("model_path", DEFAULT_MODEL_PATH)
    suffix = os.path.splitext(f.filename)[1] or ".jpg"
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            f.save(tmp_path)

        result = predict_image(tmp_path, model_path=model_path)
        _record_analysis_result("ai_detect", tmp_path, result=result, file_mime=f.mimetype)

        # --- Diagnostics (helps debug thresholding + model bias in production) ---
        # Keep these fields lightweight and numeric; clients can ignore them.
        proba = result.get("proba") if isinstance(result, dict) else None
        p_ai = None
        if isinstance(proba, list) and len(proba) >= 2:
            try:
                p_ai = float(proba[1])
            except Exception:
                p_ai = None

        confidence = None
        if isinstance(proba, list) and len(proba) >= 2:
            confidence = {"real": float(proba[0]), "fake": float(proba[1])}

        band = result.get("band")
        prediction_label = result.get("label")
        if band in {"uncertain", "likely_real", "real"}:
            prediction_label = "No strong AI signals detected"

        payload = {
            "status": "success",
            "prediction": prediction_label,
            "confidence": confidence,
            "band": band,
            "p_ai": p_ai,
            "uncertain": result.get("uncertain"),
        }
        if not getattr(g, "api_key_id", None):
            # --- Debug fields (first-party web app only; not part of the public v1 contract) ---
            payload.update(
                {
                    "backend": result.get("backend"),
                    "pred": result.get("pred"),
                    "proba": proba,
                }
            )
        return jsonify(payload)
    except Exception as e:
        _record_analysis_result("ai_detect", tmp_path, error=e, file_mime=f.mimetype)
        return jsonify({"error": f"AI Detection failed: {str(e)}", "status": "failure"}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/api/ai-heatmap")
@limiter.limit(_API_IP_SAFETY_LIMIT, key_func=get_remote_address)
@limiter.limit(_plan_limit_string, key_func=_plan_limit_key)
def api_ai_heatmap():
    if "file" not in request.files:
        return jsonify({"error": "No file part", "status": "failure"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "No selected file", "status": "failure"}), 400

    suffix = os.path.splitext(f.filename)[1] or ".jpg"
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            f.save(tmp_path)

        from heatmap import generate_ai_heatmap

        data = generate_ai_heatmap(tmp_path)
        if data is None:
            _record_analysis_result("ai_heatmap", tmp_path, error="heatmap_backend_unavailable", file_mime=f.mimetype)
            return jsonify({"status": "failure", "error": "Heatmap requires the embedding backend"}), 503

        _record_analysis_result(
            "ai_heatmap",
            tmp_path,
            result={
                "label": "heatmap",
                "band": "heatmap",
                "p_ai": data.get("p_ai"),
                "backend": "occlusion_sensitivity",
            },
            file_mime=f.mimetype,
        )
        return jsonify(
            {
                "status": "success",
                "method": "occlusion_sensitivity",
                "caveat": "Highlights regions that most influence the AI score; not proof of edited areas.",
                **data,
            }
        )
    except Exception as e:
        _record_analysis_result("ai_heatmap", tmp_path, error=e, file_mime=f.mimetype)
        return jsonify({"error": f"Heatmap failed: {str(e)}", "status": "failure"}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
