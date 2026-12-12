
from flask import Flask
from flask_cors import CORS
from sqlalchemy import event

from backend.app.core.config import Config
from backend.app.database.extensions import db, migrate
from backend.app.api.routes.health import health_bp
import backend.app.models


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

    # Configure SQLAlchemy before initializing extensions.
    app.config["SQLALCHEMY_DATABASE_URI"] = Config.DATABASE_URL
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
        "pool_pre_ping": True,
    }

    # Apply test overrides.
    if test_config:
        app.config.update(test_config)

    app.json.sort_keys = False

    # Initialize database extensions.
    db.init_app(app)
    migrate.init_app(app, db)

    # Enable SQLite foreign-key enforcement.
    with app.app_context():
        engine = db.engine

        if engine.dialect.name == "sqlite":
            event.listen(
                engine,
                "connect",
                enable_sqlite_foreign_keys,
            )

    # Configure frontend access.
    CORS(
        app,
        resources={
            f"{Config.API_PREFIX}/*": {
                "origins": Config.CORS_ORIGINS
            }
        },
    )

    # Register API routes.
    app.register_blueprint(
        health_bp,
        url_prefix=Config.API_PREFIX,
    )

    return app
