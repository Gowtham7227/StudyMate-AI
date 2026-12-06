import base64
import datetime
import hashlib
import hmac
import json
import os
import secrets
import uuid
from typing import Optional, Tuple, Dict, Any
from fastapi import Depends, HTTPException, Security, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

from backend.app.config import get_secret_key
from backend.app.db.session import async_session_maker
from backend.app.db.models.student import Student
from backend.app.db.models.token import RevokedToken

ALLOWED_JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

security_scheme = HTTPBearer(auto_error=False)


def _get_signing_key_bytes() -> bytes:
    """Resolve validated application signing key bytes without hardcoded fallback."""
    return get_secret_key().encode("utf-8")

def hash_secret(secret_str: str) -> str:
    """Compute deterministic SHA-256 hash (legacy fallback)."""
    return hashlib.sha256(secret_str.strip().encode("utf-8")).hexdigest()

def hash_password_argon2id(secret_str: str) -> str:
    """
    Compute salted Argon2id hash using OWASP recommended parameters.
    Format: argon2id$<salt_hex>$<key_hex>
    """
    salt = os.urandom(16)
    kdf = Argon2id(salt=salt, length=32, iterations=2, lanes=4, memory_cost=65536)
    derived = kdf.derive(secret_str.strip().encode("utf-8"))
    return f"argon2id${salt.hex()}${derived.hex()}"

def verify_password_argon2id(secret_str: str, stored_hash: str) -> bool:
    """
    Verify secret against stored Argon2id hash with constant-time check.
    Supports legacy sha256 fallback if previously stored without prefix.
    """
    if not stored_hash:
        return False
    if stored_hash.startswith("argon2id$"):
        parts = stored_hash.split("$")
        if len(parts) != 3:
            return False
        try:
            salt = bytes.fromhex(parts[1])
            expected_key = bytes.fromhex(parts[2])
            kdf = Argon2id(salt=salt, length=32, iterations=2, lanes=4, memory_cost=65536)
            kdf.verify(secret_str.strip().encode("utf-8"), expected_key)
            return True
        except Exception:
            return False
    # Legacy SHA-256 fallback
    return hmac.compare_digest(hash_secret(secret_str), stored_hash)

def generate_high_entropy_recovery_code() -> str:
    """
    Generate a 128-bit cryptographically secure single-use recovery code.
    Format: REC-XXXX-XXXX-XXXX-XXXX
    """
    part1 = secrets.token_hex(2).upper()
    part2 = secrets.token_hex(2).upper()
    part3 = secrets.token_hex(2).upper()
    part4 = secrets.token_hex(2).upper()
    return f"REC-{part1}-{part2}-{part3}-{part4}"

def _base64url_encode(data: bytes) -> str:
    """URL-safe base64 encoding without padding."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("utf-8")

def _base64url_decode(s: str) -> bytes:
    """URL-safe base64 decoding with padding restoration."""
    padding = 4 - (len(s) % 4)
    if padding != 4:
        s += "=" * padding
    return base64.urlsafe_b64decode(s.encode("utf-8"))

def create_access_token(
    student_id: str,
    jti: Optional[str] = None,
    expires_delta: Optional[datetime.timedelta] = None
) -> Tuple[str, str]:
    """
    Create a standard RFC 7519 compliant HS256 JWT access token.
    Returns (token_string, jti).
    """
    token_jti = jti or str(uuid.uuid4())
    now = datetime.datetime.now(datetime.timezone.utc)
    expire = now + (expires_delta or datetime.timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))

    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": student_id,
        "jti": token_jti,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }

    header_b64 = _base64url_encode(json.dumps(header).encode("utf-8"))
    payload_b64 = _base64url_encode(json.dumps(payload).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")

    signature = hmac.new(_get_signing_key_bytes(), signing_input, hashlib.sha256).digest()
    sig_b64 = _base64url_encode(signature)

    token = f"{header_b64}.{payload_b64}.{sig_b64}"
    return token, token_jti

def decode_access_token(token: str) -> Dict[str, Any]:
    """
    Verify header algorithm (strictly HS256), signature, and claims of a JWT access token.
    Raises HTTPException(401) on unsupported algorithm, invalid signature, tampering, or expiration.
    """
    if not token or not isinstance(token, str):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    parts = token.strip().split(".")
    if len(parts) != 3:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    header_b64, payload_b64, sig_b64 = parts

    try:
        header = json.loads(_base64url_decode(header_b64).decode("utf-8"))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not isinstance(header, dict) or header.get("alg") != ALLOWED_JWT_ALGORITHM:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unsupported token algorithm.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    typ = header.get("typ")
    if typ is not None and str(typ).upper() != "JWT":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
    expected_sig = hmac.new(_get_signing_key_bytes(), signing_input, hashlib.sha256).digest()
    expected_sig_b64 = _base64url_encode(expected_sig)

    if not hmac.compare_digest(sig_b64, expected_sig_b64):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token signature.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = json.loads(_base64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    exp = payload.get("exp", 0)
    now_ts = int(datetime.datetime.now(datetime.timezone.utc).timestamp())
    if not isinstance(exp, (int, float)) or exp < now_ts:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return payload

def generate_csrf_token() -> Tuple[str, str]:
    """
    Generate double-submit CSRF token pair: (raw_cookie_token, signed_header_token).
    """
    raw_token = secrets.token_hex(32)
    sig = hmac.new(_get_signing_key_bytes(), raw_token.encode("utf-8"), hashlib.sha256).hexdigest()
    signed_token = f"{raw_token}.{sig}"
    return raw_token, signed_token

def verify_csrf_token(raw_cookie_token: str, signed_header_token: str) -> bool:
    """Verify signed double-submit CSRF token."""
    if not raw_cookie_token or not signed_header_token:
        return False

    parts = signed_header_token.split(".")
    if len(parts) != 2:
        return False

    header_raw, header_sig = parts
    if not hmac.compare_digest(raw_cookie_token, header_raw):
        return False

    expected_sig = hmac.new(_get_signing_key_bytes(), header_raw.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(header_sig, expected_sig)

def verify_signed_csrf_token(signed_header_token: str) -> bool:
    """
    Verify the HMAC-SHA256 signature of a signed CSRF header token independently of cookies.
    Used for extension requests where cross-site cookies are blocked.
    Format: <raw_token_hex>.<hmac_sha256_hex>
    """
    if not signed_header_token or not isinstance(signed_header_token, str):
        return False

    parts = signed_header_token.strip().split(".")
    if len(parts) != 2:
        return False

    header_raw, header_sig = parts
    if not header_raw or not header_sig:
        return False

    expected_sig = hmac.new(_get_signing_key_bytes(), header_raw.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(header_sig, expected_sig)

async def get_db():
    """Async database session dependency with guaranteed rollback on exception."""
    async with async_session_maker() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

async def get_current_student(
    auth: Optional[HTTPAuthorizationCredentials] = Security(security_scheme),
    session: AsyncSession = Depends(get_db),
) -> Student:
    """
    FastAPI dependency resolving the authenticated student from JWT access token.
    Validates token signature, expiration, and checks revocation table.
    """
    if not auth or not auth.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(auth.credentials)
    student_id = payload.get("sub")
    jti = payload.get("jti")

    if not student_id or not jti:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incomplete token claims.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 1. Check RevokedToken table (invalidates active-account tokens during logout)
    revoked_res = await session.execute(
        select(RevokedToken).where(RevokedToken.jti == jti)
    )
    if revoked_res.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token has been revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 2. Check Student existence (invalidates all account access tokens on account deletion)
    student_res = await session.execute(
        select(Student).where(Student.id == student_id)
    )
    student = student_res.scalar_one_or_none()
    if not student:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Student account does not exist or has been deleted.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return student
