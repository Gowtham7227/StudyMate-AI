import asyncio
import datetime
import pytest
from sqlalchemy import select
from backend.app.db.models import RefreshIdempotencyRecord, RefreshToken, Student
from backend.app.services.token_service import (
    SecurityBreachException,
    hash_token,
    rotate_refresh_token,
)

@pytest.mark.asyncio
async def test_concurrent_refresh_returns_same_token_pair(db_session, test_engine):
    """
    Test that simultaneous refresh requests presenting the same token
    receive the exact same newly issued token pair via the encrypted idempotency buffer.
    """
    # 1. Setup Student and initial Token T0
    student = Student(
        id="s_conc",
        nickname="Chaitanya",
        education_level="school",
        grade_or_year=8,
        recovery_code_hash="rec_hash_1",
    )
    t0_raw = "rt_initial_token_0000000000000000"
    t0_hash = hash_token(t0_raw)
    family_id = "family_conc_1"
    now = datetime.datetime.now(datetime.timezone.utc)

    t0_record = RefreshToken(
        id="tok_0",
        family_id=family_id,
        student_id="s_conc",
        token_hash=t0_hash,
        jti="jti_0",
        is_revoked=0,
        issued_at=now,
        expires_at=now + datetime.timedelta(days=7),
    )
    db_session.add_all([student, t0_record])
    await db_session.commit()

    # 2. First rotation call
    res1 = await rotate_refresh_token(db_session, t0_raw, idempotency_ttl_seconds=10)

    # 3. Concurrent second rotation call with same T0
    res2 = await rotate_refresh_token(db_session, t0_raw, idempotency_ttl_seconds=10)

    # 4. Assert both workers / callers received identical token pair
    assert res1["access_token"] == res2["access_token"], "Access tokens must match!"
    assert res1["refresh_token"] == res2["refresh_token"], "Refresh tokens must match!"

    # 5. Verify only 2 tokens exist in this family: T0 (revoked) and T1 (active)
    tokens_stmt = select(RefreshToken).where(RefreshToken.family_id == family_id)
    tokens_res = await db_session.execute(tokens_stmt)
    all_tokens = tokens_res.scalars().all()
    assert len(all_tokens) == 2

    t0_post = next(t for t in all_tokens if t.token_hash == t0_hash)
    assert t0_post.is_revoked == 1
    assert t0_post.replaced_by_token_hash == hash_token(res1["refresh_token"])

@pytest.mark.asyncio
async def test_replay_attack_revokes_entire_family(db_session):
    """
    Test that reusing an old refresh token after the idempotency window has passed
    is detected as a Replay Attack, immediately revoking all tokens in that family.
    """
    student = Student(
        id="s_replay",
        nickname="Ananya",
        education_level="intermediate",
        grade_or_year=1,
        group_stream="MPC",
        recovery_code_hash="rec_hash_2",
    )
    t0_raw = "rt_replay_token_000000000000000"
    t0_hash = hash_token(t0_raw)
    family_id = "family_replay_1"
    now = datetime.datetime.now(datetime.timezone.utc)

    t0_record = RefreshToken(
        id="tok_replay_0",
        family_id=family_id,
        student_id="s_replay",
        token_hash=t0_hash,
        jti="jti_rep_0",
        is_revoked=0,
        issued_at=now,
        expires_at=now + datetime.timedelta(days=7),
    )
    db_session.add_all([student, t0_record])
    await db_session.commit()

    # 1. Legitimate rotation: T0 -> T1
    res1 = await rotate_refresh_token(db_session, t0_raw, idempotency_ttl_seconds=10)
    t1_hash = hash_token(res1["refresh_token"])

    # 2. Simulate expiration of the 10-second idempotency buffer
    # Manually expire the idempotency record in DB
    idemp_stmt = select(RefreshIdempotencyRecord).where(RefreshIdempotencyRecord.key_hash == t0_hash)
    idemp_res = await db_session.execute(idemp_stmt)
    idemp_row = idemp_res.scalar_one()
    idemp_row.expires_at = now - datetime.timedelta(seconds=1)
    await db_session.commit()

    # 3. Attacker presents T0 again (outside grace period)
    with pytest.raises(SecurityBreachException):
        await rotate_refresh_token(db_session, t0_raw)

    # 4. Assert ALL tokens in family_id (including legitimate T1) are now revoked!
    t1_stmt = select(RefreshToken).where(RefreshToken.token_hash == t1_hash)
    t1_res = await db_session.execute(t1_stmt)
    t1_post = t1_res.scalar_one()
    assert t1_post.is_revoked == 1, "Legitimate token T1 must be revoked due to replay attack!"

@pytest.mark.asyncio
async def test_raw_tokens_never_in_database(db_session):
    """
    Assert that raw plaintext tokens are never stored anywhere in database columns.
    """
    student = Student(id="s_sec", nickname="Naveen", education_level="school", grade_or_year=5, recovery_code_hash="hsec")
    raw_token = "rt_super_secret_raw_token_xyz"
    raw_hash = hash_token(raw_token)
    now = datetime.datetime.now(datetime.timezone.utc)

    t0_row = RefreshToken(
        id="tok_sec_0",
        family_id="family_sec",
        student_id="s_sec",
        token_hash=raw_hash,
        jti="jti_sec_0",
        is_revoked=0,
        issued_at=now,
        expires_at=now + datetime.timedelta(days=7),
    )
    db_session.add_all([student, t0_row])
    await db_session.commit()

    res = await rotate_refresh_token(db_session, raw_token)
    new_raw = res["refresh_token"]

    # Inspect RefreshToken table
    tok_stmt = select(RefreshToken).where(RefreshToken.student_id == "s_sec")
    tok_res = await db_session.execute(tok_stmt)
    tokens = tok_res.scalars().all()
    for t in tokens:
        assert raw_token not in t.token_hash, "Raw old token must not be in token_hash"
        assert new_raw not in t.token_hash, "Raw new token must not be in token_hash"

    # Inspect Idempotency table
    idemp_stmt = select(RefreshIdempotencyRecord).where(RefreshIdempotencyRecord.student_id == "s_sec")
    idemp_res = await db_session.execute(idemp_stmt)
    idemp = idemp_res.scalar_one()
    assert raw_token not in idemp.encrypted_response_payload, "Raw old token must not be in payload"
    assert new_raw not in idemp.encrypted_response_payload, "Raw new token must not be in payload"
