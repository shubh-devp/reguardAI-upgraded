import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path


os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


os.chdir(PROJECT_ROOT)

from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.middleware.proxy_fix import ProxyFix

from src.retrieval.health import RetrieverUnavailable
from src.database.sql_manager import (
    init_db,
    insert_audit_run,
    list_audit_runs,
    get_audit_run,
    delete_audit_run,
)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

for logger_name in ("reguard", "src", "werkzeug"):
    logging.getLogger(logger_name).setLevel(logging.INFO)

logger = logging.getLogger("reguard.api")

# build the tables once at startup. before this, init_db() only ran the first
# time the orchestrator was created, so on a fresh deploy GET /api/audits failed
# with "no such table: audit_runs" until one audit had been run.
try:
    init_db()
except Exception:
    logger.exception("Could not initialise the audit database")

app = Flask(__name__)

# The host sits behind a proxy, so trust exactly one forwarded hop. That makes
# request.remote_addr the real client; the header on its own is caller-supplied
# and cannot be trusted.
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1)


ALLOWED_ORIGINS = [origin.strip() for origin in os.environ.get("ALLOWED_ORIGINS", "").split(",") if origin.strip()]
CORS(
    app,
    origins=ALLOWED_ORIGINS or ["http://localhost:5173"],
    expose_headers=["X-Request-Id"],
    allow_headers=["Content-Type", "X-Request-Id", "X-Session-Id"],
)

SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9-]{16,64}$")

MIN_CLAUSE_CHARS = 10
MAX_CLAUSE_CHARS = 10000


MAX_BODY_BYTES = 64 * 1024
app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES


# Run with a single gunicorn worker: the rate limiter and the daily cap are
# counters held in memory, so more than one worker would each keep its own.
RATE_LIMIT_PER_MINUTE = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "6"))
RATE_LIMIT_WINDOW_SECONDS = 60
DAILY_AUDIT_LIMIT = int(os.environ.get("DAILY_AUDIT_LIMIT", "200"))


_orchestrator = None
_orchestrator_lock = threading.Lock()

_rate_windows = {}
_rate_lock = threading.Lock()

_daily_counts = {}
_daily_lock = threading.Lock()


def get_orchestrator():
    global _orchestrator
    if _orchestrator is None:
        with _orchestrator_lock:
            if _orchestrator is None:
                from src.agents.orchestrator import ReguardOrchestrator

                logger.info("Loading agents, corpus and vector store (first run only)")
                _orchestrator = ReguardOrchestrator()
                logger.info("Orchestrator ready")
    return _orchestrator


def warm_up():
    try:
        get_orchestrator()
    except Exception:
        logger.exception("Warm-up failed; the first audit will try again")


def error_response(code, message, status, request_id):
    return jsonify({"error": message, "code": code, "request_id": request_id}), status


def validate(body):
    if not isinstance(body, dict):
        return None, "Request body must be a JSON object."

    clause_text = body.get("clause_text")
    if clause_text is None or (isinstance(clause_text, str) and not clause_text.strip()):
        return None, "clause_text is required."
    if not isinstance(clause_text, str):
        return None, "clause_text must be a string."

    clause_text = clause_text.strip()
    if len(clause_text) < MIN_CLAUSE_CHARS:
        return None, f"clause_text must be at least {MIN_CLAUSE_CHARS} characters."
    if len(clause_text) > MAX_CLAUSE_CHARS:
        return None, f"clause_text must be at most {MAX_CLAUSE_CHARS} characters."

    return clause_text, None


def _optional_string(body, key, fallback):
    """Read an optional string field, ignoring a wrong-typed value."""
    value = body.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return fallback


def valid_session_id(session_id):
    """A session id is 16 to 64 characters of letters, digits or hyphens."""
    return bool(session_id) and bool(SESSION_ID_PATTERN.match(session_id))


def request_session_id():
    """The caller's session id, or None when it is missing or malformed."""
    session_id = (request.headers.get("X-Session-Id") or "").strip()
    return session_id if valid_session_id(session_id) else None


def rate_limit(caller, now=None):
    """Count one request against a caller's per-minute window.

    Returns ``(allowed, remaining, retry_after_seconds)``. Disabled when
    RATE_LIMIT_PER_MINUTE is 0, which is what tests and local development use.
    """
    if RATE_LIMIT_PER_MINUTE <= 0:
        return True, RATE_LIMIT_PER_MINUTE, 0

    now = now if now is not None else time.time()
    with _rate_lock:
        window_start, count = _rate_windows.get(caller, (now, 0))
        if now - window_start >= RATE_LIMIT_WINDOW_SECONDS:
            window_start, count = now, 0
        count += 1
        _rate_windows[caller] = (window_start, count)

        if len(_rate_windows) > 1024:
            # Without this the table grows with every distinct caller, which on a
            # 512 MB instance is a slow leak an attacker controls.
            cutoff = now - RATE_LIMIT_WINDOW_SECONDS
            for key in [key for key, (start, _) in _rate_windows.items() if start < cutoff]:
                del _rate_windows[key]

    retry_after = max(0, int(window_start + RATE_LIMIT_WINDOW_SECONDS - now))
    return count <= RATE_LIMIT_PER_MINUTE, max(0, RATE_LIMIT_PER_MINUTE - count), retry_after


def daily_cap(now=None):
    """Count one audit against today's budget.

    The counter is per UTC day and lives in memory, so it resets when the
    process restarts. Returns ``(allowed, remaining)`` and is off when
    DAILY_AUDIT_LIMIT is 0, which is what tests set.
    """
    if DAILY_AUDIT_LIMIT <= 0:
        return True, 0

    now = now if now is not None else time.time()
    day = time.strftime("%Y-%m-%d", time.gmtime(now))

    with _daily_lock:
        if day not in _daily_counts:
            _daily_counts.clear()
            _daily_counts[day] = 0
        if _daily_counts[day] >= DAILY_AUDIT_LIMIT:
            return False, 0
        _daily_counts[day] += 1
        return True, DAILY_AUDIT_LIMIT - _daily_counts[day]


@app.before_request
def assign_request_id():
    """Give every request an id, so a report can be traced to its log lines."""
    request.request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:12]


@app.after_request
def tag_response(response):
    response.headers["X-Request-Id"] = getattr(request, "request_id", "-")
    return response


@app.errorhandler(404)
def handle_not_found(_error):
    return error_response(
        "not_found",
        f"{request.method} {request.path} is not a route. Use POST /api/audit.",
        404,
        getattr(request, "request_id", "-"),
    )


@app.errorhandler(405)
def handle_method_not_allowed(_error):
    return error_response(
        "method_not_allowed",
        f"{request.method} is not allowed on {request.path}.",
        405,
        getattr(request, "request_id", "-"),
    )


@app.errorhandler(413)
def handle_too_large(_error):
    return error_response(
        "body_too_large",
        f"Request body must be at most {MAX_BODY_BYTES} bytes.",
        413,
        getattr(request, "request_id", "-"),
    )


@app.errorhandler(500)
def handle_server_error(_error):
    """A crash must still answer with JSON, because the frontend parses JSON."""
    return error_response(
        "internal_error",
        "The audit pipeline failed. Check the server log for the traceback.",
        500,
        getattr(request, "request_id", "-"),
    )


@app.route("/", methods=["GET"])
def index():
    """Opening the base URL should not look like a broken deployment."""
    return jsonify(
        {
            "service": "reguard-ai",
            "status": "ok",
            "endpoints": {
                "health": "GET /api/health",
                "ready": "GET /api/ready",
                "metrics": "GET /api/metrics",
                "audit": "POST /api/audit",
            },
        }
    ), 200


@app.route("/api/health", methods=["GET"])
def health():
    """Cheap liveness check. Does not touch the models, so it cannot be slow."""
    return jsonify({"status": "ok", "service": "reguard-ai"}), 200


@app.route("/api/ready", methods=["GET"])
def ready():
    """Dependency-aware check: can an audit actually retrieve evidence?

    The port being open says nothing about whether retrieval works, and the
    deployment failure this project hit was exactly that gap.

    Imported from src.retrieval.health, which touches only the filesystem. Pulling
    in the retriever module here would drag ChromaDB, onnxruntime and LangChain into
    a request thread - tens of seconds on a cold container, which is long enough to
    be marked unhealthy and restarted if this endpoint is used as a health check.
    """
    from src.retrieval.health import corpus_status

    status = corpus_status()
    # Files being present is not enough: the index must also match the corpus,
    # otherwise an audit cannot retrieve any evidence.
    is_ready = bool(status["retrieval_ready"] and status["index_matches_corpus"])
    return jsonify(
        {
            "status": "ready" if is_ready else "degraded",
            "service": "reguard-ai",
            "orchestrator_loaded": _orchestrator is not None,
            "retrieval": status,
        }
    ), (200 if is_ready else 503)


@app.route("/api/metrics", methods=["GET"])
def metrics():
    """The measured evaluation results, so the dashboard shows real numbers.

    Served from the files the evaluation scripts write. Nothing here is typed in
    by hand, and the dashboard reads the same artefact the README quotes.
    """
    from src.evaluation import results

    return jsonify(results.headline()), 200


@app.route("/api/audit", methods=["POST"])
def run_audit():
    started = time.time()
    request_id = request.request_id

    # ProxyFix already turned the forwarded hop into remote_addr, so that is the
    # caller. The raw X-Forwarded-For header is caller-supplied and not trusted.
    caller = request.remote_addr or "unknown"

    allowed, remaining, retry_after = rate_limit(caller)
    if not allowed:
        logger.warning("Rate limit hit by %s (request %s)", caller, request_id)
        response, status = error_response(
            "rate_limited",
            f"Too many audits. Try again in {retry_after} seconds.",
            429,
            request_id,
        )
        response.headers["Retry-After"] = str(retry_after)
        return response, status

    if request.content_length and request.content_length > MAX_BODY_BYTES:
        # Answered before the body is parsed, so a huge upload is not buffered.
        return error_response(
            "body_too_large",
            f"Request body must be at most {MAX_BODY_BYTES} bytes.",
            413,
            request_id,
        )

    body = request.get_json(silent=True)
    clause_text, error = validate(body)
    if error:
        logger.warning("Rejected audit request %s: %s", request_id, error)
        return error_response("invalid_request", error, 400, request_id)

    # No key means every model call would fail, so say so up front instead of
    # burning one of the day's audits on a request that cannot work.
    if not os.environ.get("GEMINI_API_KEY"):
        logger.warning("Audit refused: GEMINI_API_KEY is not set (request %s)", request_id)
        return error_response(
            "not_configured",
            "The server has no Gemini API key configured.",
            503,
            request_id,
        )

    # Counted only now, so an invalid request never uses up the day's budget.
    within_daily, _daily_remaining = daily_cap()
    if not within_daily:
        logger.warning("Daily audit limit reached (request %s)", request_id)
        return error_response(
            "daily_limit_reached",
            f"The daily audit limit of {DAILY_AUDIT_LIMIT} is reached. Please try again after midnight UTC.",
            429,
            request_id,
        )

    policy_name = _optional_string(body, "policy_name", "policy.txt")
    full_text = _optional_string(body, "full_text", clause_text)

    try:
        result = get_orchestrator().run(policy_name, full_text, clause_text)
    except RetrieverUnavailable:
        logger.warning("Retrieval unavailable (request %s)", request_id)
        return error_response(
            "retrieval_unavailable",
            "The retrieval index is not available. Please try again later.",
            503,
            request_id,
        )
    except Exception:
        # The traceback goes to the log, not to the caller: it can name internal
        # paths and model details that are not useful to whoever submitted the
        # clause.
        logger.exception("Audit failed (request %s)", request_id)
        return error_response(
            "audit_failed",
            "The audit pipeline failed. Check the server log for the traceback.",
            500,
            request_id,
        )

    logger.info(
        "Audit %s finished in %.1fs with status=%s (rate limit remaining %d)",
        request_id, time.time() - started, result.get("status"), remaining,
    )
    result["request_id"] = request_id

    # Saving the history is a convenience: if it fails the audit itself is still
    # valid, so this must never turn a good answer into an error.
    session_id = request_session_id()
    if session_id:
        try:
            insert_audit_run(session_id, clause_text, result.get("status"), json.dumps(result))
        except Exception:
            logger.exception("Could not save the audit history (request %s)", request_id)

    return jsonify(result), 200


def _require_session(request_id):
    """Return the session id, or a 400 response when it is missing or malformed."""
    session_id = request_session_id()
    if session_id is None:
        return None, error_response(
            "invalid_session",
            "A valid X-Session-Id header (16-64 letters, digits or hyphens) is required.",
            400,
            request_id,
        )
    return session_id, None


@app.route("/api/audits", methods=["GET"])
def list_audits():
    session_id, error = _require_session(request.request_id)
    if error:
        return error
    return jsonify({"runs": list_audit_runs(session_id)}), 200


@app.route("/api/audits/<int:run_id>", methods=["GET"])
def get_one_audit(run_id):
    session_id, error = _require_session(request.request_id)
    if error:
        return error

    run = get_audit_run(session_id, run_id)
    if run is None:
        return error_response("not_found", f"Audit run {run_id} was not found.", 404, request.request_id)
    return jsonify(run), 200


@app.route("/api/audits/<int:run_id>", methods=["DELETE"])
def delete_one_audit(run_id):
    session_id, error = _require_session(request.request_id)
    if error:
        return error

    if not delete_audit_run(session_id, run_id):
        return error_response("not_found", f"Audit run {run_id} was not found.", 404, request.request_id)
    return jsonify({"deleted": True, "id": run_id}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"

    if os.environ.get("WARMUP", "0") == "1":
        threading.Thread(target=warm_up, daemon=True).start()
        logger.info("Warm-up started in the background")
    else:
        logger.info("Warm-up disabled; the first audit will load the retrieval stack")

    logger.info("Reguard AI backend listening on port %s", port)
    app.run(host="0.0.0.0", port=port, debug=debug)
