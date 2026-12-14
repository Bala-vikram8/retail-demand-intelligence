"""
Role-Based Access Control (RBAC), Signed JWT Authentication, Rate Limiting, and Audit Helper.

Supported Roles (Section 21):
- `viewer`: Read-only access to dashboards, forecasts, models, metrics, DQ, and monitoring.
- `analyst`: `viewer` + trigger batch forecast jobs & run stochastic inventory simulations.
- `model_reviewer`: `analyst` + promote approved candidate models & execute model rollbacks.
- `administrator`: Full privileges including dataset ingestion, Gold feature regeneration, and training job creation.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.models import AuditEvent
from backend.app.db.session import get_db

VALID_ROLES = ("viewer", "analyst", "model_reviewer", "administrator")

ROLE_HIERARCHY: dict[str, set[str]] = {
    "viewer": {"viewer"},
    "analyst": {"viewer", "analyst"},
    "model_reviewer": {"viewer", "analyst", "model_reviewer"},
    "administrator": {"viewer", "analyst", "model_reviewer", "administrator"},
}

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    username: str
    role: str
    auth_mechanism: str


def issue_jwt_token(username: str, role: str, expires_minutes: int | None = None) -> str:
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported RBAC role: {role}")
    settings = get_settings()
    exp_m = expires_minutes or settings.jwt_access_token_expire_minutes
    now = datetime.now(UTC)
    payload = {
        "sub": username,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=exp_m)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def get_current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    x_demo_role: str | None = Header(default=None, alias="X-Demo-Role"),
    x_demo_user: str | None = Header(default=None, alias="X-Demo-User"),
) -> AuthenticatedPrincipal:
    settings = get_settings()

    # 1. Prefer signed Bearer JWT whenever supplied
    if credentials and credentials.credentials:
        try:
            decoded = jwt.decode(
                credentials.credentials,
                settings.jwt_secret_key,
                algorithms=[settings.jwt_algorithm],
            )
            role = str(decoded.get("role", "")).strip().lower()
            sub = str(decoded.get("sub", "")).strip()
            if role not in VALID_ROLES or not sub:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail={"error_code": "INVALID_TOKEN_CLAIMS", "message": "Token missing valid role or subject."},
                )
            return AuthenticatedPrincipal(username=sub, role=role, auth_mechanism="jwt_bearer")
        except jwt.PyJWTError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"error_code": "INVALID_JWT", "message": f"Invalid or expired bearer token: {exc}"},
            ) from exc

    # 2. Demo Persona Header — STRICTLY forbidden in production or when ENABLE_DEMO_AUTH=false
    if settings.app_env.lower() != "production" and settings.enable_demo_auth:
        role = (x_demo_role or "viewer").strip().lower()
        if role not in VALID_ROLES:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"error_code": "INVALID_DEMO_ROLE", "message": f"Unknown role '{role}'. Allowed: {VALID_ROLES}"},
            )
        user = (x_demo_user or f"demo_{role}").strip()[:80]
        return AuthenticatedPrincipal(username=user, role=role, auth_mechanism="dev_demo_persona")

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"error_code": "AUTHENTICATION_REQUIRED", "message": "Valid JWT Bearer authentication is required."},
    )


def record_audit_event(
    db: Session,
    principal: AuthenticatedPrincipal,
    action: str,
    resource_type: str,
    resource_id: str,
    outcome: str,
    details: dict[str, Any] | None = None,
) -> None:
    evt = AuditEvent(
        actor=principal.username,
        actor_role=principal.role,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        outcome=outcome,
        details_json=details or {},
    )
    db.add(evt)
    db.commit()


def require_min_role(min_role: str) -> Callable[..., AuthenticatedPrincipal]:
    if min_role not in VALID_ROLES:
        raise ValueError(f"Invalid min_role specification: {min_role}")

    def _dependency(
        request: Request,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
        db: Session = Depends(get_db),
    ) -> AuthenticatedPrincipal:
        effective = ROLE_HIERARCHY.get(principal.role, set())
        if min_role not in effective:
            record_audit_event(
                db=db,
                principal=principal,
                action=f"{request.method} {request.url.path}",
                resource_type="api_endpoint",
                resource_id=request.url.path,
                outcome="DENIED",
                details={"required_min_role": min_role, "actual_role": principal.role},
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error_code": "INSUFFICIENT_ROLE_PRIVILEGES",
                    "message": f"Role '{principal.role}' is not authorized; requires at least '{min_role}'.",
                },
            )
        return principal

    return _dependency


class SlidingWindowRateLimiter:
    """Thread-safe in-process sliding window rate limiter per client IP / user identity."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check_or_raise(self, client_key: str, limit_per_minute: int) -> None:
        if limit_per_minute <= 0:
            return
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            dq = self._hits[client_key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= limit_per_minute:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail={
                        "error_code": "RATE_LIMIT_EXCEEDED",
                        "message": f"Rate limit of {limit_per_minute} requests/minute exceeded.",
                    },
                )
            dq.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter()
