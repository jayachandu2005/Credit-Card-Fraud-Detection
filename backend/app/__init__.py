
from flask import Flask
from flask_cors import CORS
from sqlalchemy import event

from backend.app.core.config import Config
from backend.app.database.extensions import db, migrate, jwt

from backend.app.api.routes.health import health_bp
from backend.app.api.routes.fraud import fraud_bp
from backend.app.api.routes.auth import auth_bp
from backend.app.models.revoked_token import RevokedToken
from backend.app.api.routes.admin import admin_bp
from backend.app.api.routes.datasets import datasets_bp
from backend.app.api.routes.automl import automl_bp
from backend.app.api.routes.chatbot import chatbot_bp
from backend.app.api.routes.reports import reports_bp

import backend.app.models
import logging

def enable_sqlite_foreign_keys(dbapi_connection, connection_record):
    """Enable SQLite foreign-key enforcement for each new connection."""
    cursor = dbapi_connection.cursor()

    try:
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


def create_app(test_config=None):
    Config.validate()

    app = Flask(__name__)
    app.config.from_object(Config)

    app.logger.setLevel(
        getattr(logging, app.config["LOG_LEVEL"])
    )
    app.config["SQLALCHEMY_DATABASE_URI"] = Config.DATABASE_URL
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
        "pool_pre_ping": True,
    }

    if test_config:
        app.config.update(test_config)

    app.json.sort_keys = False

    db.init_app(app)
    migrate.init_app(app, db)
    jwt.init_app(app)

    @jwt.token_in_blocklist_loader
    def is_token_revoked(jwt_header, jwt_payload):
        token_id = jwt_payload["jti"]

        return (
            db.session.query(RevokedToken.id)
            .filter_by(jti=token_id)
            .first()
            is not None
        )

    with app.app_context():
        engine = db.engine

        if engine.dialect.name == "sqlite":
            event.listen(
                engine,
                "connect",
                enable_sqlite_foreign_keys,
            )

    CORS(
        app,
        resources={
            f"{Config.API_PREFIX}/*": {
                "origins": Config.CORS_ORIGINS
            }
        },
    )

    app.register_blueprint(
        health_bp,
        url_prefix=Config.API_PREFIX,
    )

    app.register_blueprint(
        fraud_bp,
        url_prefix=Config.API_PREFIX,
    )

    app.register_blueprint(
        auth_bp,
        url_prefix=Config.API_PREFIX,
    )

    app.register_blueprint(
         admin_bp,
         url_prefix=Config.API_PREFIX,
    )

    app.register_blueprint(
         datasets_bp,
         url_prefix=Config.API_PREFIX,
    )

    app.register_blueprint(
         automl_bp,
         url_prefix=Config.API_PREFIX,
    )

    app.register_blueprint(
         chatbot_bp,
         url_prefix=Config.API_PREFIX,
    )

    app.register_blueprint(
         reports_bp,
         url_prefix=Config.API_PREFIX,
    )

    return app
