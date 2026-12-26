import os
import datetime
import secrets
import uuid
from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException, Request, Response, Security, status
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, model_serializer
from sqlalchemy import select, delete, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.session import get_session_dialect_name

from backend.app.db.models.student import Student
from backend.app.db.models.token import RefreshToken, RevokedToken
from backend.app.services.token_service import (
    TokenService,
    InvalidTokenException,
    SecurityBreachException,
    hash_token,
)
from backend.app.services.audio_cleanup_service import AudioCleanupService
from backend.app.services.audio_storage import get_audio_storage_provider
from backend.app.api.routes.audio import STORAGE_DIR

_DEFAULT_AUTH_STORAGE_DIR = STORAGE_DIR
from backend.app.api.rate_limiter import RateLimiter
from backend.app.api.security import (
    get_db,
    get_current_student,
    create_access_token,
    decode_access_token,
    hash_secret,
    hash_password_argon2id,
    verify_password_argon2id,
    generate_high_entropy_recovery_code,
    generate_csrf_token,
    verify_csrf_token,
    verify_signed_csrf_token,
    security_scheme,
)
from backend.app.api.middleware import normalize_origin
from backend.app.config import get_cookie_samesite, get_cookie_secure

router = APIRouter(prefix="/auth", tags=["Authentication"])

VERIFIED_EXTENSION_ORIGIN = "chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf"

def validate_extension_fallback_request(
    request: Request,
    is_extension_fallback: bool,
    require_csrf: bool = False,
) -> None:
    """
    Enforce security requirements for explicit extension fallback requests:
    1. Origin header is MANDATORY and must match VERIFIED_EXTENSION_ORIGIN exactly.
    2. If require_csrf is True (refresh and logout), require valid signed X-CSRF-Token
       header (or double-submit if cookie is present).
    """
    if not is_extension_fallback:
        return

    origin = request.headers.get("origin")
    if not origin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Origin header required for extension fallback.",
        )

    if normalize_origin(origin) != VERIFIED_EXTENSION_ORIGIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Untrusted extension origin.",
        )

    if require_csrf:
        cookie_csrf = request.cookies.get("csrf_token")
        header_csrf = request.headers.get("x-csrf-token")

        if cookie_csrf:
            if not header_csrf or not verify_csrf_token(cookie_csrf, header_csrf):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="CSRF validation failed: missing or invalid X-CSRF-Token.",
                )
        else:
            if not header_csrf or not verify_signed_csrf_token(header_csrf):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="CSRF validation failed: missing or invalid signed X-CSRF-Token.",
                )

# Optional module-level overrides (preserved for isolated test monkeypatching).
# When None, cookie policy is resolved dynamically at runtime via config helpers
# so all strict environments ('production', 'prod', 'staging', 'stage') receive Secure cookies.
COOKIE_SECURE: Optional[bool] = None
COOKIE_SAMESITE: Optional[str] = None


def _effective_cookie_secure() -> bool:
    if COOKIE_SECURE is not None:
        return bool(COOKIE_SECURE)
    return get_cookie_secure()


def _effective_cookie_samesite() -> str:
    if COOKIE_SAMESITE is not None:
        return COOKIE_SAMESITE.strip().lower()
    return get_cookie_samesite()


def _set_auth_cookies(response: Response, *, refresh_token: str, raw_csrf: str) -> None:
    secure_flag = _effective_cookie_secure()
    samesite_val = _effective_cookie_samesite()
    response.set_cookie(
        key="refresh_token",
        value=refresh_token,
        httponly=True,
        samesite=samesite_val,
        secure=secure_flag,
        path="/api/v1/auth",
        max_age=7 * 24 * 3600,
    )
    response.set_cookie(
        key="csrf_token",
        value=raw_csrf,
        httponly=False,
        samesite=samesite_val,
        secure=secure_flag,
        path="/",
        max_age=7 * 24 * 3600,
    )


def _clear_auth_cookies(response: Response) -> None:
    secure_flag = _effective_cookie_secure()
    samesite_val = _effective_cookie_samesite()
    response.delete_cookie(
        "refresh_token",
        path="/api/v1/auth",
        httponly=True,
        samesite=samesite_val,
        secure=secure_flag,
    )
    response.delete_cookie(
        "csrf_token",
        path="/",
        httponly=False,
        samesite=samesite_val,
        secure=secure_flag,
    )

login_limiter = RateLimiter("auth_login", limit=10, window_seconds=60)
register_limiter = RateLimiter("auth_register", limit=10, window_seconds=60)
refresh_limiter = RateLimiter("auth_refresh", limit=30, window_seconds=60)

# Schemas
class StudentRegisterRequest(BaseModel):
    nickname: str = Field(min_length=2, max_length=50)
    education_level: str = Field(description="'school' or 'intermediate'")
    grade_or_year: int = Field(description="1-10 for school, 1-2 for intermediate")
    group_stream: Optional[str] = Field(default=None, description="MPC or BiPC for intermediate, None for school")
    preferred_language: str = Field(default="te-IN")
    parent_acknowledged: bool = Field(default=False)
    state_code: Optional[str] = Field(default=None, description="Explicit student-selected state ('andhra_pradesh' or 'telangana'); never inferred")
    board_code: Optional[str] = Field(default=None, description="Optional explicit curriculum board code")
    academic_year: Optional[str] = Field(default=None, max_length=20)
    subjects: Optional[List[str]] = None
    client_mode: Optional[str] = Field(default=None, description="Set to 'extension_session_fallback' to request refresh token in response JSON")

class StudentLoginRequest(BaseModel):
    student_id: str
    recovery_code: Optional[str] = None
    recovery_phrase: Optional[str] = None
    client_mode: Optional[str] = Field(default=None, description="Set to 'extension_session_fallback' to request refresh token in response JSON")

class TokenRefreshRequest(BaseModel):
    refresh_token: Optional[str] = Field(default=None, description="Raw refresh token for explicit extension fallback when cookies are blocked")
    client_mode: Optional[str] = Field(default=None, description="Must be 'extension_session_fallback' to return refresh token in response JSON")

class TokenLogoutRequest(BaseModel):
    refresh_token: Optional[str] = Field(default=None, description="Raw refresh token to revoke if cookies are blocked")
    client_mode: Optional[str] = Field(default=None, description="Set to 'extension_session_fallback' to revoke via extension fallback")

class AuthResponse(BaseModel):
    student_id: str
    nickname: str
    education_level: str
    grade_or_year: int
    group_stream: Optional[str]
    access_token: str
    token_type: str = "bearer"
    csrf_token: str
    recovery_code: Optional[str] = None
    recovery_phrase: Optional[str] = None
    refresh_token: Optional[str] = None
    state_code: Optional[str] = None
    board_code: Optional[str] = None

    @model_serializer(mode="wrap")
    def serialize_model(self, handler):
        data = handler(self)
        if self.refresh_token is None and "refresh_token" in data:
            del data["refresh_token"]
        if self.state_code is None and "state_code" in data:
            del data["state_code"]
        if self.board_code is None and "board_code" in data:
            del data["board_code"]
        return data

@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def register_student(
    request: Request,
    req: StudentRegisterRequest,
    response: Response,
    db: AsyncSession = Depends(get_db),
    _limiter: None = Depends(register_limiter),
):
    """
    Onboard a student, enforce education tier constraints, issue JWT access token,
    set HttpOnly refresh cookie, and generate a 128-bit single-use recovery code.
    """
    is_extension_fallback = req.client_mode == "extension_session_fallback"
    validate_extension_fallback_request(request, is_extension_fallback=is_extension_fallback, require_csrf=False)
    level = req.education_level.lower().strip()
    grade = req.grade_or_year
    raw_stream = req.group_stream.strip().upper() if req.group_stream else None
    stream = "BiPC" if raw_stream == "BIPC" else raw_stream

    # Validate tier rules matching SQLite compound constraint
    if level == "school":
        if not (1 <= grade <= 10):
            raise HTTPException(
                status_code=400,
                detail="School grade must be between 1 and 10."
            )
        if stream is not None:
            raise HTTPException(
                status_code=400,
                detail="group_stream must be null for School students."
            )
    elif level == "intermediate":
        if grade not in (1, 2):
            raise HTTPException(
                status_code=400,
                detail="Intermediate year must be 1 or 2."
            )
        if stream not in ("MPC", "BiPC"):
            raise HTTPException(
                status_code=400,
                detail="Intermediate stream must be explicitly 'MPC' or 'BiPC'."
            )
    else:
        raise HTTPException(
            status_code=400,
            detail="education_level must be 'school' or 'intermediate'."
        )

    # 1. Generate high-entropy recovery code and hash with salted Argon2id
    recovery_code = generate_high_entropy_recovery_code()
    recovery_hash = hash_password_argon2id(recovery_code)
    student_id = f"std_{uuid.uuid4().hex[:12]}"

    # 2. Persist Student
    student = Student(
        id=student_id,
        nickname=req.nickname.strip(),
        education_level=level,
        grade_or_year=grade,
        group_stream=stream,
        preferred_language=req.preferred_language,
        parent_acknowledged=1 if req.parent_acknowledged else 0,
        recovery_code_hash=recovery_hash,
    )
    db.add(student)
    await db.flush()

    resolved_state: Optional[str] = None
    resolved_board: Optional[str] = None
    if req.state_code or req.board_code:
        from backend.app.services.curriculum_intelligence_service import (
            upsert_student_curriculum_profile,
        )
        from backend.app.services.textbook_knowledge_service import (
            SUPPORTED_STATES,
            board_to_state_code,
            normalize_state_code,
            validate_state_board_pair,
        )

        try:
            eff_state = normalize_state_code(req.state_code) if req.state_code else None
            if req.board_code:
                eff_board = req.board_code.strip().lower()
                eff_state = validate_state_board_pair(eff_state, eff_board)
            elif eff_state in SUPPORTED_STATES:
                s_meta = SUPPORTED_STATES[eff_state]
                eff_board = (
                    s_meta["default_inter_board"] if level == "intermediate" else s_meta["default_school_board"]
                )
            else:
                raise ValueError("Explicit board_code is required when state is not specified.")
            prof_res = await upsert_student_curriculum_profile(
                db,
                student_id=student_id,
                board_code=eff_board,
                state_code=eff_state,
                academic_year=req.academic_year,
                class_or_year=grade,
                stream_code=stream,
                subjects=req.subjects,
                medium=req.preferred_language,
            )
            prof = prof_res.get("profile") or {}
            resolved_state = prof.get("state_code") or board_to_state_code(eff_board)
            resolved_board = prof.get("board_code") or eff_board
        except ValueError as exc:
            await db.rollback()
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    # 3. Create initial Refresh Token
    family_id = f"fam_{uuid.uuid4().hex}"
    raw_refresh = f"rt_{secrets.token_hex(24)}"
    refresh_hash = hash_token(raw_refresh)
    now = datetime.datetime.now(datetime.timezone.utc)

    refresh_row = RefreshToken(
        id=str(uuid.uuid4()),
        family_id=family_id,
        student_id=student_id,
        token_hash=refresh_hash,
        jti=str(uuid.uuid4()),
        is_revoked=0,
        issued_at=now,
        expires_at=now + datetime.timedelta(days=7),
    )
    db.add(refresh_row)
    await db.commit()

    # 4. Issue access token and CSRF tokens
    access_token, _ = create_access_token(student_id=student_id)
    raw_csrf, signed_csrf = generate_csrf_token()

    # 5. Set environment-aware secure cookies
    _set_auth_cookies(response, refresh_token=raw_refresh, raw_csrf=raw_csrf)

    is_extension_fallback = req.client_mode == "extension_session_fallback"

    return AuthResponse(
        student_id=student.id,
        nickname=student.nickname,
        education_level=student.education_level,
        grade_or_year=student.grade_or_year,
        group_stream=student.group_stream,
        access_token=access_token,
        recovery_code=recovery_code,
        recovery_phrase=recovery_code,
        csrf_token=signed_csrf,
        refresh_token=raw_refresh if is_extension_fallback else None,
        state_code=resolved_state,
        board_code=resolved_board,
    )

@router.post("/login", response_model=AuthResponse)
async def login_student(
    request: Request,
    req: StudentLoginRequest,
    response: Response,
    db: AsyncSession = Depends(get_db),
    _limiter: None = Depends(login_limiter),
):
    """
    Authenticate a student using student_id and recovery code.
    Enforces single-use recovery code invalidation and salted Argon2id verification.
    """
    is_extension_fallback = req.client_mode == "extension_session_fallback"
    validate_extension_fallback_request(request, is_extension_fallback=is_extension_fallback, require_csrf=False)

    provided_code = req.recovery_code or req.recovery_phrase
    if not provided_code:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid student ID or recovery phrase.",
        )

    stmt = select(Student).where(Student.id == req.student_id.strip())
    res = await db.execute(stmt)
    student = res.scalar_one_or_none()

    if not student or not student.recovery_code_hash:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid student ID or recovery phrase.",
        )

    old_hash = student.recovery_code_hash
    if not verify_password_argon2id(provided_code.strip(), old_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid student ID or recovery phrase.",
        )

    # Atomic Single-Use Compare-and-Swap (CAS):
    # Conditionally update the recovery hash only if it still matches the verified prior hash.
    # If another concurrent request already rotated the hash, rowcount is 0.
    new_recovery_code = generate_high_entropy_recovery_code()
    new_recovery_hash = hash_password_argon2id(new_recovery_code)

    update_stmt = (
        update(Student)
        .where(Student.id == student.id, Student.recovery_code_hash == old_hash)
        .values(recovery_code_hash=new_recovery_hash)
    )
    update_res = await db.execute(update_stmt)
    if update_res.rowcount != 1:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid student ID or recovery phrase.",
        )

    # Issue new refresh token
    family_id = f"fam_{uuid.uuid4().hex}"
    raw_refresh = f"rt_{secrets.token_hex(24)}"
    refresh_hash = hash_token(raw_refresh)
    now = datetime.datetime.now(datetime.timezone.utc)

    refresh_row = RefreshToken(
        id=str(uuid.uuid4()),
        family_id=family_id,
        student_id=student.id,
        token_hash=refresh_hash,
        jti=str(uuid.uuid4()),
        is_revoked=0,
        issued_at=now,
        expires_at=now + datetime.timedelta(days=7),
    )
    db.add(refresh_row)
    await db.commit()

    access_token, _ = create_access_token(student_id=student.id)
    raw_csrf, signed_csrf = generate_csrf_token()

    _set_auth_cookies(response, refresh_token=raw_refresh, raw_csrf=raw_csrf)

    is_extension_fallback = req.client_mode == "extension_session_fallback"

    return AuthResponse(
        student_id=student.id,
        nickname=student.nickname,
        education_level=student.education_level,
        grade_or_year=student.grade_or_year,
        group_stream=student.group_stream,
        access_token=access_token,
        recovery_code=new_recovery_code,
        recovery_phrase=new_recovery_code,
        csrf_token=signed_csrf,
        refresh_token=raw_refresh if is_extension_fallback else None,
    )

@router.post("/refresh")
async def refresh_tokens(
    request: Request,
    response: Response,
    body: Optional[TokenRefreshRequest] = None,
    db: AsyncSession = Depends(get_db),
    _limiter: None = Depends(refresh_limiter),
):
    """
    Concurrency-safe refresh token rotation using TokenService with idempotency buffer.
    - Default web requests: reads HttpOnly cookie, returns NO refresh token in JSON.
    - Explicit extension fallback: reads body.refresh_token, returns rotated token in JSON.
    """
    is_extension_fallback = bool(
        body
        and (body.client_mode == "extension_session_fallback" or (body.refresh_token and body.refresh_token.strip()))
    )

    validate_extension_fallback_request(request, is_extension_fallback=is_extension_fallback, require_csrf=True)

    if is_extension_fallback:
        old_raw = body.refresh_token.strip() if (body and body.refresh_token) else None
    else:
        old_raw = request.cookies.get("refresh_token")

    if not old_raw:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token missing." if is_extension_fallback else "Refresh token cookie missing.",
        )

    try:
        rotation_res = await TokenService.rotate_refresh_token(db, old_raw)
    except SecurityBreachException as e:
        _clear_auth_cookies(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Security alert: {e}",
        )
    except InvalidTokenException as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid refresh token: {e}",
        )

    new_raw_refresh = rotation_res["refresh_token"]
    access_token = rotation_res["access_token"]
    raw_csrf, signed_csrf = generate_csrf_token()

    # Always set HttpOnly cookie for browser/cookie-compatible environments
    _set_auth_cookies(response, refresh_token=new_raw_refresh, raw_csrf=raw_csrf)

    res_data = {
        "access_token": access_token,
        "token_type": "bearer",
        "csrf_token": signed_csrf,
    }

    # CRITICAL: Return refresh_token in JSON ONLY when explicitly requested by validated extension fallback
    if is_extension_fallback:
        res_data["refresh_token"] = new_raw_refresh

    return res_data

@router.post("/logout")
async def logout_student(
    request: Request,
    response: Response,
    body: Optional[TokenLogoutRequest] = None,
    auth: Optional[HTTPAuthorizationCredentials] = Security(security_scheme),
    db: AsyncSession = Depends(get_db),
):
    """
    Revoke active refresh token family and current access JWT jti, then clear auth cookies.
    """
    is_extension_fallback = bool(
        body and (body.client_mode == "extension_session_fallback" or (body.refresh_token and body.refresh_token.strip()))
    )
    validate_extension_fallback_request(request, is_extension_fallback=is_extension_fallback, require_csrf=True)

    # 1. Revoke Access JWT jti if provided
    if auth and auth.credentials:
        try:
            payload = decode_access_token(auth.credentials)
            jti = payload.get("jti")
            student_id = payload.get("sub")
            exp = payload.get("exp")
            if jti and student_id and exp:
                expires_at = datetime.datetime.fromtimestamp(exp, tz=datetime.timezone.utc)
                insert_fn = pg_insert if get_session_dialect_name(db) == "postgresql" else sqlite_insert
                await db.execute(
                    insert_fn(RevokedToken)
                    .values(
                        jti=jti,
                        student_id=student_id,
                        revoked_at=datetime.datetime.now(datetime.timezone.utc),
                        expires_at=expires_at,
                    )
                    .on_conflict_do_nothing(index_elements=["jti"])
                )
        except Exception:
            pass

    # 2. Revoke Refresh Token family (supports cookie or extension body fallback)
    raw_refresh = request.cookies.get("refresh_token") or (body.refresh_token.strip() if body and body.refresh_token else None)
    if raw_refresh:
        h = hash_token(raw_refresh)
        res = await db.execute(select(RefreshToken).where(RefreshToken.token_hash == h))
        tok = res.scalar_one_or_none()
        if tok:
            from sqlalchemy import update
            await db.execute(
                update(RefreshToken)
                .where(RefreshToken.family_id == tok.family_id)
                .values(is_revoked=1)
            )

    await db.commit()
    _clear_auth_cookies(response)
    return {"detail": "Logged out successfully."}

@router.delete("/delete-account")
async def delete_student_account(
    request: Request,
    response: Response,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
):
    """
    Permanently delete student account, physically unlink associated audio files from disk,
    and cascade-delete all associated database records.

    Architectural Token Invalidation & Revocation Design:
    - RevokedToken invalidates active-account tokens during logout.
    - Student record deletion invalidates all account access tokens because get_current_student
      checks student existence on every protected request.
    - RefreshToken rows are deleted through the existing database foreign key cascade.
    - Do not add RevokedToken entries during account deletion because student_id has a
      cascading foreign key (ON DELETE CASCADE) enforced with PRAGMA foreign_keys=ON;
      any RevokedToken row for this student is automatically purged when the Student row is deleted.
    """
    # 1. Physically delete all audio artifacts for this student via active storage provider
    storage_provider = None
    if STORAGE_DIR != _DEFAULT_AUTH_STORAGE_DIR:
        storage_provider = get_audio_storage_provider(storage_dir=STORAGE_DIR)
    else:
        storage_provider = getattr(getattr(request.app, "state", None), "audio_storage", None)
        if storage_provider is None:
            storage_provider = get_audio_storage_provider(storage_dir=STORAGE_DIR)

    await AudioCleanupService.delete_student_audio_files(
        db,
        current_student.id,
        STORAGE_DIR,
        storage_provider=storage_provider,
    )

    # 2. Delete student record from database (cascades to RefreshToken, AudioArtifact, etc.)
    await db.delete(current_student)
    await db.commit()

    _clear_auth_cookies(response)
    return {"detail": "Student account and all associated data permanently deleted."}
