import base64
import datetime
import hashlib
import json
import os
import uuid
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import get_secret_key
from backend.app.db.models import RefreshIdempotencyRecord, RefreshToken, RevokedToken

class SecurityBreachException(Exception):
    """Raised when a revoked refresh token is reused (Replay Attack)."""
    pass

class InvalidTokenException(Exception):
    """Raised when an invalid or expired token is presented."""
    pass

def hash_token(raw_token: str) -> str:
    """Compute deterministic SHA-256 hash of raw token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

def get_encryption_key(secret: str | None = None) -> bytes:
    """Derive 256-bit encryption key from the validated shared application secret."""
    raw_secret = secret if secret is not None else get_secret_key()
    return hashlib.sha256(raw_secret.encode("utf-8")).digest()

def encrypt_payload(data: dict, key: bytes) -> tuple[str, str, str]:
    """Encrypt payload using AES-256-GCM. Returns (ciphertext_b64, nonce_hex, tag_hex)."""
    aesgcm = AESGCM(key)
    nonce = os.urandom(12)  # 96-bit nonce for GCM
    data_bytes = json.dumps(data).encode("utf-8")
    # AESGCM in cryptography appends the 16-byte tag to the ciphertext
    ct_and_tag = aesgcm.encrypt(nonce, data_bytes, None)
    ciphertext = ct_and_tag[:-16]
    tag = ct_and_tag[-16:]
    return (
        base64.b64encode(ciphertext).decode("utf-8"),
        nonce.hex(),
        tag.hex(),
    )

def decrypt_payload(ciphertext_b64: str, nonce_hex: str, tag_hex: str, key: bytes) -> dict:
    """Decrypt payload using AES-256-GCM."""
    aesgcm = AESGCM(key)
    nonce = bytes.fromhex(nonce_hex)
    tag = bytes.fromhex(tag_hex)
    ciphertext = base64.b64decode(ciphertext_b64)
    decrypted_bytes = aesgcm.decrypt(nonce, ciphertext + tag, None)
    return json.loads(decrypted_bytes.decode("utf-8"))

def _ensure_utc(dt: datetime.datetime) -> datetime.datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def _supports_row_locking(session: AsyncSession) -> bool:
    bind = getattr(session, "bind", None)
    if bind is None and hasattr(session, "get_bind"):
        try:
            bind = session.get_bind()
        except Exception:
            bind = None
    dialect = getattr(bind, "dialect", None)
    name = (getattr(dialect, "name", "") or "").strip().lower()
    return name in ("postgresql", "postgres", "mysql")


async def _read_idempotency_cache(
    session: AsyncSession,
    old_hash: str,
    now: datetime.datetime,
    key: bytes,
) -> dict | None:
    idemp_stmt = select(RefreshIdempotencyRecord).where(
        RefreshIdempotencyRecord.key_hash == old_hash,
        RefreshIdempotencyRecord.expires_at > now,
    )
    idemp_res = await session.execute(idemp_stmt)
    cached_record = idemp_res.scalar_one_or_none()
    if cached_record:
        return decrypt_payload(
            cached_record.encrypted_response_payload,
            cached_record.nonce_hex,
            cached_record.auth_tag_hex,
            key,
        )
    return None


async def rotate_refresh_token(
    session: AsyncSession,
    old_raw_token: str,
    secret_key: bytes | None = None,
    idempotency_ttl_seconds: int = 10,
) -> dict:
    """
    Atomic, concurrency-safe token rotation using PostgreSQL `FOR UPDATE` row locking
    when supported, conditional compare-and-swap (`WHERE is_revoked = 0`) updates,
    10s encrypted idempotency buffer, and family-wide replay attack revocation.
    """
    key = secret_key or get_encryption_key()
    old_hash = hash_token(old_raw_token)
    now = datetime.datetime.now(datetime.timezone.utc)

    # 1. Check idempotency records for simultaneous in-flight rotation
    cached_payload = await _read_idempotency_cache(session, old_hash, now, key)
    if cached_payload is not None:
        return cached_payload

    # 2. Look up token in database (with row-level lock on PostgreSQL/row-locking backends)
    token_stmt = select(RefreshToken).where(RefreshToken.token_hash == old_hash)
    if _supports_row_locking(session):
        token_stmt = token_stmt.with_for_update()
    token_res = await session.execute(token_stmt)
    token_row = token_res.scalar_one_or_none()

    if not token_row:
        raise InvalidTokenException("Refresh token does not exist.")

    # 3. Check for Replay Attack (token was already rotated and idempotency buffer expired)
    if token_row.is_revoked == 1:
        # Re-check idempotency cache in case another transaction just committed while we waited on FOR UPDATE
        cached_after_lock = await _read_idempotency_cache(session, old_hash, now, key)
        if cached_after_lock is not None:
            return cached_after_lock

        revoke_family_stmt = (
            update(RefreshToken)
            .where(RefreshToken.family_id == token_row.family_id)
            .values(is_revoked=1)
        )
        await session.execute(revoke_family_stmt)
        await session.commit()
        raise SecurityBreachException(
            f"Replay attack detected on token family {token_row.family_id}! All family tokens revoked."
        )

    # 4. Check token expiration
    if _ensure_utc(token_row.expires_at) <= now:
        await session.execute(
            update(RefreshToken)
            .where(RefreshToken.id == token_row.id, RefreshToken.is_revoked == 0)
            .values(is_revoked=1)
        )
        await session.commit()
        raise InvalidTokenException("Refresh token has expired.")

    # 5. Mint new token pair (fail closed if access token generation fails)
    new_raw_refresh = f"rt_{uuid.uuid4().hex}_{uuid.uuid4().hex}"
    new_hash = hash_token(new_raw_refresh)

    from backend.app.api.security import create_access_token
    new_access_token, new_jti = create_access_token(student_id=token_row.student_id)

    # 6. Atomic compare-and-swap rotation (`WHERE is_revoked = 0`) to prevent double-spend races
    cas_stmt = (
        update(RefreshToken)
        .where(RefreshToken.id == token_row.id, RefreshToken.is_revoked == 0)
        .values(
            is_revoked=1,
            rotated_at=now,
            replaced_by_token_hash=new_hash,
        )
    )
    cas_res = await session.execute(cas_stmt)
    if cas_res.rowcount != 1:
        await session.rollback()
        cached_race = await _read_idempotency_cache(session, old_hash, now, key)
        if cached_race is not None:
            return cached_race

        await session.execute(
            update(RefreshToken)
            .where(RefreshToken.family_id == token_row.family_id)
            .values(is_revoked=1)
        )
        await session.commit()
        raise SecurityBreachException(
            f"Concurrent replay detected on token family {token_row.family_id}! All family tokens revoked."
        )

    # 7. Create new refresh token row
    new_token_row = RefreshToken(
        id=str(uuid.uuid4()),
        family_id=token_row.family_id,
        student_id=token_row.student_id,
        token_hash=new_hash,
        jti=new_jti,
        is_revoked=0,
        replaced_by_token_hash=None,
        issued_at=now,
        expires_at=now + datetime.timedelta(days=7),
    )
    session.add(new_token_row)

    # Encrypt response payload for the idempotency buffer
    response_payload = {
        "access_token": new_access_token,
        "refresh_token": new_raw_refresh,
        "token_type": "bearer",
        "student_id": token_row.student_id,
    }
    ct_b64, nonce_h, tag_h = encrypt_payload(response_payload, key)

    idempotency_entry = RefreshIdempotencyRecord(
        key_hash=old_hash,
        family_id=token_row.family_id,
        student_id=token_row.student_id,
        encrypted_response_payload=ct_b64,
        nonce_hex=nonce_h,
        auth_tag_hex=tag_h,
        created_at=now,
        expires_at=now + datetime.timedelta(seconds=idempotency_ttl_seconds),
    )
    session.add(idempotency_entry)

    from sqlalchemy.exc import IntegrityError
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        cached_race = await _read_idempotency_cache(session, old_hash, now, key)
        if cached_race is not None:
            return cached_race
        raise InvalidTokenException("Concurrent token rotation collision.")

    return response_payload

async def cleanup_expired_revoked_tokens(
    db: AsyncSession,
    now: Optional[datetime.datetime] = None,
    *,
    grace_seconds: int = 300,
    batch_size: int = 500,
) -> int:
    """
    Prune up to `batch_size` expired `revoked_tokens` rows past `grace_seconds`.
    Unexpired JWT revocation entries are strictly preserved.
    """
    effective_now = _ensure_utc(now) if now is not None else datetime.datetime.now(datetime.timezone.utc)
    cutoff = effective_now - datetime.timedelta(seconds=max(0, int(grace_seconds)))
    limit = max(1, int(batch_size))
    jti_subq = (
        select(RevokedToken.jti)
        .where(RevokedToken.expires_at <= cutoff)
        .order_by(RevokedToken.expires_at.asc())
        .limit(limit)
    )
    res = await db.execute(delete(RevokedToken).where(RevokedToken.jti.in_(jti_subq)))
    return int(res.rowcount or 0)


async def cleanup_expired_refresh_idempotency(
    db: AsyncSession,
    now: Optional[datetime.datetime] = None,
    *,
    grace_seconds: int = 60,
    batch_size: int = 500,
) -> int:
    """
    Prune up to `batch_size` expired `refresh_idempotency_records` rows past `grace_seconds`.
    Active idempotency buffers and `refresh_tokens` family records are never deleted.
    """
    effective_now = _ensure_utc(now) if now is not None else datetime.datetime.now(datetime.timezone.utc)
    cutoff = effective_now - datetime.timedelta(seconds=max(0, int(grace_seconds)))
    limit = max(1, int(batch_size))
    key_subq = (
        select(RefreshIdempotencyRecord.key_hash)
        .where(RefreshIdempotencyRecord.expires_at <= cutoff)
        .order_by(RefreshIdempotencyRecord.expires_at.asc())
        .limit(limit)
    )
    res = await db.execute(delete(RefreshIdempotencyRecord).where(RefreshIdempotencyRecord.key_hash.in_(key_subq)))
    return int(res.rowcount or 0)


class TokenService:
    """Class wrapper for token rotation and hashing operations."""
    hash_token = staticmethod(hash_token)
    get_encryption_key = staticmethod(get_encryption_key)
    encrypt_payload = staticmethod(encrypt_payload)
    decrypt_payload = staticmethod(decrypt_payload)
    rotate_refresh_token = staticmethod(rotate_refresh_token)
    cleanup_expired_revoked_tokens = staticmethod(cleanup_expired_revoked_tokens)
    cleanup_expired_refresh_idempotency = staticmethod(cleanup_expired_refresh_idempotency)
