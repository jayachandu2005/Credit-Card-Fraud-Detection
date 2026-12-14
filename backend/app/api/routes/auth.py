
import re

from flask import Blueprint, jsonify, request
from flask_jwt_extended import (
    create_access_token,
    get_jwt_identity,
    jwt_required,
)
from sqlalchemy.exc import IntegrityError

from backend.app.database.extensions import db
from backend.app.models.user import User
from flask_jwt_extended import get_jwt
from backend.app.models.revoked_token import RevokedToken


auth_bp = Blueprint("auth", __name__)


def error_response(message, status_code):
    return jsonify({
        "success": False,
        "message": message,
    }), status_code


def valid_email(email):
    return (
        isinstance(email, str)
        and len(email) <= 255
        and re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) is not None
    )


@auth_bp.route("/auth/register", methods=["POST"])
def register():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return error_response("A valid JSON object is required.", 400)

    allowed_fields = {"email", "full_name", "password"}

    if set(data) - allowed_fields:
        return error_response("Unexpected registration fields.", 400)

    email = data.get("email")
    full_name = data.get("full_name")
    password = data.get("password")

    if not valid_email(email):
        return error_response("A valid email address is required.", 400)

    if not isinstance(full_name, str):
        return error_response("Full name is required.", 400)

    full_name = full_name.strip()

    if len(full_name) < 2 or len(full_name) > 150:
        return error_response("Full name must contain 2 to 150 characters.", 400)

    if not isinstance(password, str) or len(password) < 12:
        return error_response(
            "Password must contain at least 12 characters.",
            400,
        )

    email = email.strip().lower()

    if User.query.filter_by(email=email).first():
        return error_response("An account with this email already exists.", 409)

    user = User(
        email=email,
        full_name=full_name,
        role="user",
        is_active=True,
    )

    try:
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
    except ValueError as exc:
        db.session.rollback()
        return error_response(str(exc), 400)
    except IntegrityError:
        db.session.rollback()
        return error_response("An account with this email already exists.", 409)

    return jsonify({
        "success": True,
        "message": "Account registered successfully.",
        "user": user.to_dict(),
    }), 201


@auth_bp.route("/auth/login", methods=["POST"])
def login():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return error_response("A valid JSON object is required.", 400)

    if set(data) != {"email", "password"}:
        return error_response("Email and password are required.", 400)

    email = data.get("email")
    password = data.get("password")

    if not isinstance(email, str) or not isinstance(password, str):
        return error_response("Invalid email or password.", 401)

    user = User.query.filter_by(email=email.strip().lower()).first()

    if not user or not user.check_password(password):
        return error_response("Invalid email or password.", 401)

    if not user.is_active:
        return error_response("This account is inactive.", 403)

    access_token = create_access_token(
        identity=str(user.id),
        additional_claims={"role": user.role},
    )

    return jsonify({
        "success": True,
        "message": "Login successful.",
        "access_token": access_token,
        "token_type": "Bearer",
        "user": user.to_dict(),
    }), 200


@auth_bp.route("/auth/me", methods=["GET"])
@jwt_required()
def current_user():
    identity = get_jwt_identity()

    try:
        user_id = int(identity)
    except (TypeError, ValueError):
        return error_response("Invalid authentication identity.", 401)

    user = db.session.get(User, user_id)

    if not user or not user.is_active:
        return error_response("User account is unavailable.", 401)

    return jsonify({
        "success": True,
        "user": user.to_dict(),
    }), 200


@auth_bp.route("/auth/logout", methods=["POST"])
@jwt_required()
def logout():
    token_data = get_jwt()
    token_id = token_data["jti"]

    try:
        revoked_token = RevokedToken(
            jti=token_id,
            user_id=int(get_jwt_identity()),
        )

        db.session.add(revoked_token)
        db.session.commit()

    except Exception:
        db.session.rollback()
        return error_response("Unable to complete logout.", 500)

    return jsonify({
        "success": True,
        "message": "Logout successful. Access token revoked.",
    }), 200
