
from functools import wraps

from flask import Blueprint, jsonify, request
from flask_jwt_extended import get_jwt_identity, jwt_required
from sqlalchemy import func

from backend.app.database.extensions import db
from backend.app.models.user import User


admin_bp = Blueprint("admin", __name__)


def error_response(message, status_code):
    return jsonify({
        "success": False,
        "message": message,
    }), status_code


def admin_required():
    """Allow only active administrators using the current database role."""

    def decorator(view_function):
        @wraps(view_function)
        @jwt_required()
        def wrapped(*args, **kwargs):
            identity = get_jwt_identity()

            try:
                user_id = int(identity)
            except (TypeError, ValueError):
                return error_response("Invalid authentication identity.", 401)

            user = db.session.get(User, user_id)

            if not user or not user.is_active:
                return error_response("User account is unavailable.", 401)

            if user.role != "admin":
                return error_response("Administrator access required.", 403)

            return view_function(*args, **kwargs)

        return wrapped

    return decorator


@admin_bp.route("/admin/users", methods=["GET"])
@admin_required()
def list_users():
    try:
        page = int(request.args.get("page", 1))
        per_page = int(request.args.get("per_page", 20))
    except (TypeError, ValueError):
        return error_response("Page values must be integers.", 400)

    if page < 1 or per_page < 1 or per_page > 100:
        return error_response(
            "Page must be positive and per_page must be between 1 and 100.",
            400,
        )

    pagination = (
        User.query
        .order_by(User.id.asc())
        .paginate(page=page, per_page=per_page, error_out=False)
    )

    return jsonify({
        "success": True,
        "users": [user.to_dict() for user in pagination.items],
        "pagination": {
            "page": pagination.page,
            "per_page": pagination.per_page,
            "total_users": pagination.total,
            "total_pages": pagination.pages,
        },
    }), 200


@admin_bp.route("/admin/users/<int:user_id>/status", methods=["PATCH"])
@admin_required()
def update_user_status(user_id):
    data = request.get_json(silent=True)

    if not isinstance(data, dict) or set(data) != {"is_active"}:
        return error_response(
            "A JSON object containing only is_active is required.",
            400,
        )

    new_status = data["is_active"]

    if not isinstance(new_status, bool):
        return error_response("is_active must be true or false.", 400)

    identity = get_jwt_identity()
    current_admin_id = int(identity)

    target_user = db.session.get(User, user_id)

    if not target_user:
        return error_response("User not found.", 404)

    if target_user.id == current_admin_id and not new_status:
        return error_response("You cannot deactivate your own account.", 400)

    if target_user.role == "admin" and target_user.is_active and not new_status:
        active_admin_count = (
            db.session.query(func.count(User.id))
            .filter_by(role="admin", is_active=True)
            .scalar()
        )

        if active_admin_count <= 1:
            return error_response(
                "The last active administrator cannot be deactivated.",
                409,
            )

    target_user.is_active = new_status
    db.session.commit()

    return jsonify({
        "success": True,
        "message": "User account status updated.",
        "user": target_user.to_dict(),
    }), 200
