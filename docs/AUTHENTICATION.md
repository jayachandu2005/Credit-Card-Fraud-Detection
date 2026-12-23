# Authentication and shared workspace

## Local single-user deployment

The Docker Compose deployment enables single-user mode. The React application
opens at Overview without interactive login or registration. On startup it
requests a workspace JWT from `POST /api/v1/auth/single-user-session`. The
backend only issues that token when single-user mode is enabled and the caller
is within `SINGLE_USER_ALLOWED_NETWORKS`. Other API requests continue to
require a valid Bearer token.

Compose binds the frontend and API ports to `127.0.0.1`. Do not publish or
reverse-proxy these APIs to the public internet. The shared workspace combines
records across existing owners without changing their ownership columns.
`SINGLE_USER_OWNER_ID` may be set to an existing active user to control the
owner used for new records; if unset, the backend selects an active owner.
Account-administration endpoints are unavailable in shared mode.

## Standard multi-user authentication

Outside single-user mode, the existing `/api/v1/auth/register` and
`/api/v1/auth/login` endpoints remain available. Passwords are hashed by
Werkzeug, and JWT access tokens are returned by login and Google login.
JWT expiration is configurable with `JWT_ACCESS_TOKEN_HOURS` and defaults to
24 hours. Logout revokes the token ID in the `revoked_tokens` table.

## Google Identity Services

Set `GOOGLE_CLIENT_ID` in the backend environment and
`VITE_GOOGLE_CLIENT_ID` in the frontend environment. Both values must be the
same Google OAuth 2.0 Web Client ID.

1. Create an OAuth 2.0 Web application in Google Cloud Console.
2. Add the frontend origin to authorized JavaScript origins.
3. Configure `VITE_GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_ID`.
4. The backend verifies the ID token signature, audience, issuer, and
   verified-email claim using `google-auth`.

Google credentials are not required for the local single-user workspace.
Never put a Google client secret in frontend code.

## Password reset

In standard multi-user mode, `POST /api/v1/auth/password-reset/request`
returns a generic response that does not reveal whether an account exists.
`POST /api/v1/auth/password-reset/confirm` accepts a reset token and new
password. Reset tokens are stored as SHA-256 hashes, expire after
`PASSWORD_RESET_TOKEN_MINUTES` (30 minutes by default), and are single-use.
Production email delivery requires SMTP or another configured email provider.
Interactive password recovery is not part of the shared-workspace interface.

## Database migrations

Existing migrations include `b7c2d9e31a44` for Google identity fields and
password-reset tokens, and `c38f4d0b12ae` for report prediction sources and
fraud-prediction report types. Run migrations with:

```powershell
python -m flask --app backend.wsgi db --directory backend/migrations upgrade
```
