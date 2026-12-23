import json
import logging
import threading
import time
from collections import defaultdict, deque

from flask import Flask, g, jsonify, request
from flask_cors import CORS

from backend.app.core.config import Config
from backend.app.database.extensions import db, migrate
from backend.app.api.routes.automl import automl_bp
from backend.app.api.routes.chatbot import chatbot_bp
from backend.app.api.routes.dashboard import dashboard_bp
from backend.app.api.routes.datasets import datasets_bp
from backend.app.api.routes.fraud import fraud_bp
from backend.app.api.routes.health import health_bp
from backend.app.api.routes.reports import reports_bp
from backend.app.api.routes.workspace import workspace_bp
from backend.app.services.workspace_store import (
    WorkspaceLimitError,
    workspace_store,
)

import backend.app.models


def create_app(test_config=None):
    Config.validate()

    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    app.logger.setLevel(getattr(logging, app.config["LOG_LEVEL"]))
    app.config.setdefault("SQLALCHEMY_DATABASE_URI", "sqlite://")
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.json.sort_keys = False
    app.config.setdefault("RATE_LIMIT_REQUESTS", 120)
    app.config.setdefault("RATE_LIMIT_WINDOW_SECONDS", 60)

    workspace_store.ttl_seconds = app.config["WORKSPACE_TTL_SECONDS"]
    workspace_store.max_lifetime_seconds = app.config[
        "WORKSPACE_MAX_LIFETIME_SECONDS"
    ]
    workspace_store.max_workspaces = app.config["WORKSPACE_MAX_COUNT"]
    workspace_store.max_workspace_bytes = (
        app.config["WORKSPACE_MAX_BYTES_MB"] * 1024 * 1024
    )
    workspace_store.max_total_bytes = (
        app.config["WORKSPACE_TOTAL_BYTES_MB"] * 1024 * 1024
    )
    workspace_store.start_sweeper()

    rate_buckets = defaultdict(deque)
    rate_lock = threading.Lock()
    api_prefix = app.config["API_PREFIX"]

    @app.before_request
    def apply_request_limits_and_workspace():
        if request.method == "OPTIONS":
            return None

        if request.path.startswith(api_prefix):
            now = time.monotonic()
            window = int(app.config["RATE_LIMIT_WINDOW_SECONDS"])
            limit = int(app.config["RATE_LIMIT_REQUESTS"])
            address = request.remote_addr or "unknown"
            with rate_lock:
                bucket = rate_buckets[address]
                while bucket and now - bucket[0] >= window:
                    bucket.popleft()
                if len(bucket) >= limit:
                    return jsonify({
                        "success": False,
                        "message": "Rate limit exceeded. Please retry later.",
                    }), 429
                bucket.append(now)
                if len(rate_buckets) > 2048:
                    stale = [
                        client
                        for client, events in rate_buckets.items()
                        if not events or now - events[-1] >= window
                    ]
                    for client in stale:
                        rate_buckets.pop(client, None)

        public_paths = {
            f"{api_prefix}/health",
            f"{api_prefix}/health/ready",
            f"{api_prefix}/dashboard/overview",
        }
        session_end_path = f"{api_prefix}/workspace/end-session"
        if request.path == session_end_path and request.method == "POST":
            try:
                payload = json.loads(request.get_data(cache=True))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return jsonify({
                    "success": False,
                    "message": "A valid temporary workspace key is required.",
                }), 400
            key = payload.get("workspace_key") if isinstance(payload, dict) else None
            if not workspace_store.validate_key(key):
                return jsonify({
                    "success": False,
                    "message": "A valid temporary workspace key is required.",
                }), 400
            g.workspace_key = key
            return None
        if (
            request.path.startswith(api_prefix)
            and request.path not in public_paths
        ):
            key = request.headers.get("X-Workspace-Key")
            if not workspace_store.validate_key(key):
                return jsonify({
                    "success": False,
                    "message": "A valid temporary workspace key is required.",
                }), 400
            try:
                g.workspace = workspace_store.get_or_create(key)
            except WorkspaceLimitError as exc:
                return jsonify({"success": False, "message": str(exc)}), 503
            g.workspace.lock.acquire()
            g.workspace_locked = True

        return None

    @app.teardown_request
    def release_workspace_lock(error=None):
        if g.get("workspace_locked", False):
            g.workspace.lock.release()

    @app.after_request
    def add_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=()"
        )
        if request.path.startswith(api_prefix):
            response.headers["Cache-Control"] = "no-store"
        if app.config.get("ENVIRONMENT") == "production":
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains"
            )
        return response

    db.init_app(app)
    migrate.init_app(app, db)

    CORS(
        app,
        resources={
            f"{api_prefix}/*": {
                "origins": app.config["CORS_ORIGINS"],
                "allow_headers": ["Content-Type", "X-Workspace-Key"],
                "methods": ["GET", "POST", "DELETE", "OPTIONS"],
            }
        },
    )

    for blueprint in (
        health_bp,
        dashboard_bp,
        fraud_bp,
        datasets_bp,
        automl_bp,
        chatbot_bp,
        reports_bp,
        workspace_bp,
    ):
        app.register_blueprint(blueprint, url_prefix=api_prefix)

    return app
