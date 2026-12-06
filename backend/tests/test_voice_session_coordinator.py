"""
Phase 6.5C Step 4: Distributed Voice Session Coordinator Tests.

Tests local and deterministic mock coordinators using isolated temporary SQLite DBs
(zero Redis dependency, zero `backend/tutor_app.db` access):
1. Session lease acquisition.
2. Competing ownership attempts.
3. Lease expiration.
4. Lease renewal.
5. Safe release by current owner.
6. Old owner cannot release newer lease.
7. Monotonic fencing versions and monotonic turn generation IDs across reconnects.
8. Stale turn rejection.
9. Barge-in notification & subscriber dispatch.
10. Worker disconnect cleanup & ownership transfer.
11. Reconnection and ownership transfer over WebSocket gateway.
12. No stale durable evaluation/learner-memory commit.
13. Strict fail-closed config guard when distributed mode is requested without Redis.
"""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from starlette.testclient import TestClient

from backend.app.api.routes.voice import commit_evaluation_and_memory_atomic
from backend.app.api.security import create_access_token, get_db
from backend.app.db.models import (
    Base,
    ConversationSession,
    CurriculumSource,
    EvaluationResult,
    LearningProgress,
    Quiz,
    QuizQuestion,
    Student,
    StudentAnswer,
    StudentMisconception,
    Subject,
    Topic,
)
from backend.app.main import app
from backend.app.services.stt_service import MockStreamingSTTAdapter
from backend.app.services.tts_service import MockStreamingTTSAdapter
from backend.app.services.voice_coordinator import (
    BargeInNotification,
    CoordinatorConfigurationError,
    LocalVoiceSessionCoordinator,
    MockVoiceSessionCoordinator,
    StaleTurnGenerationError,
    get_voice_session_coordinator,
)


CREATE_AUDIO_TRIGGER_SQL = """
CREATE TRIGGER IF NOT EXISTS trg_cleanup_audio_before_delete
BEFORE DELETE ON audio_artifacts
FOR EACH ROW
BEGIN
    UPDATE student_answers
    SET audio_file_id = NULL
    WHERE audio_file_id = OLD.id AND student_id = OLD.student_id;
END;
"""


async def _create_isolated_engine(db_path: Path):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA journal_mode=WAL;"))
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text(CREATE_AUDIO_TRIGGER_SQL))
    return engine


@pytest.mark.asyncio
async def test_lease_acquisition_competing_attempts_and_expiration():
    coord = MockVoiceSessionCoordinator(worker_id="worker_a", start_time=100.0)

    # 1. Lease acquisition succeeds on unowned session
    lease_a = await coord.acquire_lease("std_1", "sess_1", worker_id="worker_a", ttl_seconds=10.0)
    assert lease_a is not None
    assert lease_a.fencing_version == 1
    assert await coord.verify_ownership(lease_a) is True

    # 2. Competing ownership attempt fails while Worker A holds active lease
    competing = await coord.acquire_lease("std_1", "sess_1", worker_id="worker_b", ttl_seconds=10.0)
    assert competing is None

    # Independent session for same student succeeds concurrently
    other_tab = await coord.acquire_lease("std_1", "sess_2", worker_id="worker_b", ttl_seconds=10.0)
    assert other_tab is not None and other_tab.fencing_version == 1

    # 3. Lease expiration lets Worker B take over with higher fencing version
    coord.advance_time(11.0)
    assert await coord.verify_ownership(lease_a) is False
    assert await coord.get_active_lease("std_1", "sess_1") is None

    lease_b = await coord.acquire_lease("std_1", "sess_1", worker_id="worker_b", ttl_seconds=15.0)
    assert lease_b is not None
    assert lease_b.fencing_version == 2
    assert lease_b.lease_token != lease_a.lease_token
    assert await coord.verify_ownership(lease_b) is True


@pytest.mark.asyncio
async def test_lease_renewal_safe_release_and_old_owner_cannot_release_newer_lease():
    coord = MockVoiceSessionCoordinator(start_time=500.0)

    lease_1 = await coord.acquire_lease("std_2", "sess_1", worker_id="w1", ttl_seconds=10.0)
    assert lease_1 is not None

    # 4. Lease renewal by current owner extends TTL without bumping fencing version
    coord.advance_time(6.0)
    renewed = await coord.renew_lease(lease_1, ttl_seconds=10.0)
    assert renewed is not None
    assert renewed.expires_at == pytest.approx(516.0)
    assert renewed.fencing_version == lease_1.fencing_version

    # Advance past renewed expiry; Worker 2 acquires newer lease
    coord.advance_time(11.0)
    assert await coord.renew_lease(lease_1, ttl_seconds=10.0) is None
    lease_2 = await coord.acquire_lease("std_2", "sess_1", worker_id="w2", ttl_seconds=20.0)
    assert lease_2 is not None and lease_2.fencing_version == 2

    # 6. Old owner CANNOT release or renew newer lease
    assert await coord.release_lease(lease_1) is False
    assert await coord.verify_ownership(lease_2) is True

    # 5. Current owner releases cleanly
    assert await coord.release_lease(lease_2) is True
    assert await coord.get_active_lease("std_2", "sess_1") is None


@pytest.mark.asyncio
async def test_monotonic_fencing_stale_turn_rejection_and_barge_in_notifications():
    coord = LocalVoiceSessionCoordinator(worker_id="w_local")
    received: list[BargeInNotification] = []

    async def _on_barge_in(note: BargeInNotification) -> None:
        received.append(note)

    sub_id = await coord.subscribe_barge_in("std_3", "sess_mono", _on_barge_in)
    try:
        lease_1 = await coord.acquire_lease("std_3", "sess_mono", worker_id="w1")
        assert lease_1 is not None
        g1 = await coord.next_turn_generation(lease_1)
        g2 = await coord.next_turn_generation(lease_1)
        assert (g1, g2) == (1, 2)

        # Turn 1 is immediately stale once Turn 2 starts
        assert await coord.validate_turn_generation("std_3", "sess_mono", g1, lease=lease_1) is False
        assert await coord.validate_turn_generation("std_3", "sess_mono", g2, lease=lease_1) is True

        # 9. Barge-in publishes notification and invalidates Turn 2
        note = await coord.publish_barge_in(
            "std_3", "sess_mono", "turn_2", turn_gen_id=g2, reason="student_interrupt"
        )
        assert note.turn_id == "turn_2"
        assert note.turn_gen_id == g2
        assert len(received) == 1 and received[0].reason == "student_interrupt"
        assert await coord.validate_turn_generation("std_3", "sess_mono", g2, lease=lease_1) is False

        # Reconnect preserves monotonic turn generation sequence (g3 == 3)
        assert await coord.release_lease(lease_1) is True
        lease_2 = await coord.acquire_lease("std_3", "sess_mono", worker_id="w2")
        assert lease_2 is not None and lease_2.fencing_version == 2
        g3 = await coord.next_turn_generation(lease_2)
        assert g3 == 3
        assert await coord.validate_turn_generation("std_3", "sess_mono", g2, lease=lease_2) is False
        assert await coord.validate_turn_generation("std_3", "sess_mono", g3, lease=lease_2) is True
    finally:
        await coord.unsubscribe_barge_in(sub_id)


@pytest.mark.asyncio
async def test_no_stale_evaluation_or_learner_memory_commit_when_fenced(tmp_path, monkeypatch):
    engine = await _create_isolated_engine(tmp_path / "stale_eval_fence.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr("backend.app.api.routes.voice.async_session_maker", maker)
    coord = MockVoiceSessionCoordinator(start_time=10.0)

    try:
        now = datetime.now(timezone.utc)
        async with maker() as s:
            async with s.begin():
                s.add(
                    Student(
                        id="std_fence_1",
                        nickname="Meera",
                        education_level="school",
                        grade_or_year=10,
                        preferred_language="te-IN",
                        recovery_code_hash="h1",
                        parent_acknowledged=1,
                        created_at=now,
                        updated_at=now,
                    )
                )
                s.add(
                    CurriculumSource(
                        id="src_f1",
                        board_or_state="NCERT",
                        academic_year="2024",
                        textbook_title="Math 10",
                        textbook_edition="1st",
                        publication_source="NCERT",
                        document_ref="D-F1",
                    )
                )
                s.add(Subject(id="sub_f1", name="Mathematics", education_level="school"))
                s.add(
                    Topic(
                        id="top_f1",
                        source_id="src_f1",
                        subject_id="sub_f1",
                        grade_or_year=10,
                        chapter_number=1,
                        chapter_title="Real Numbers",
                        learning_objectives_json='["Euclid lemma"]',
                    )
                )
                s.add(
                    ConversationSession(
                        id="sess_f1",
                        student_id="std_fence_1",
                        active_subject="Mathematics",
                        active_topic="Real Numbers",
                        remediation_count=0,
                        is_paused=0,
                        started_at=now,
                    )
                )
                s.add(
                    Quiz(
                        id="quiz_f1",
                        session_id="sess_f1",
                        student_id="std_fence_1",
                        topic_id="top_f1",
                        difficulty="medium",
                        score_percentage=0.0,
                        status="in_progress",
                        created_at=now,
                    )
                )
                s.add(
                    QuizQuestion(
                        id="qq_f1",
                        quiz_id="quiz_f1",
                        student_id="std_fence_1",
                        question_text="State Euclid division lemma.",
                        expected_answer="a = bq + r",
                        hint="0 <= r < b",
                        difficulty="medium",
                    )
                )

        # Worker A acquires lease and starts Turn gen=1
        lease_a = await coord.acquire_lease("std_fence_1", "sess_f1", worker_id="wA", ttl_seconds=5.0)
        assert lease_a is not None
        gen_1 = await coord.next_turn_generation(lease_a)
        assert gen_1 == 1

        # Lease expires and Worker B takes ownership + starts Turn gen=2
        coord.advance_time(6.0)
        lease_b = await coord.acquire_lease("std_fence_1", "sess_f1", worker_id="wB", ttl_seconds=30.0)
        assert lease_b is not None
        gen_2 = await coord.next_turn_generation(lease_b)
        assert gen_2 == 2

        # Worker A's delayed Turn gen=1 attempts durable commit -> MUST fail closed!
        with pytest.raises(StaleTurnGenerationError):
            await commit_evaluation_and_memory_atomic(
                student_id="std_fence_1",
                session_id="sess_f1",
                turn_id="turn_stale_1",
                user_message="wrong delayed answer",
                eval_res={"is_correct": False, "score": 0.0, "misconception": "Stale confusion", "feedback": "Old"},
                perf_data={"new_mastery": 0.2},
                pending_quiz_meta={
                    "question_id": "qq_f1",
                    "quiz_id": "quiz_f1",
                    "topic_id": "top_f1",
                    "question_text": "State Euclid division lemma.",
                },
                explicit_topic_id="top_f1",
                turn_gen_id=gen_1,
                coordinator=coord,
                session_lease=lease_a,
            )

        # Zero durable rows mutated by stale Turn 1
        async with maker() as s:
            assert (await s.execute(select(func.count(StudentAnswer.id)))).scalar_one() == 0
            assert (await s.execute(select(func.count(EvaluationResult.id)))).scalar_one() == 0
            assert (await s.execute(select(func.count(StudentMisconception.id)))).scalar_one() == 0
            assert (await s.execute(select(func.count(LearningProgress.id)))).scalar_one() == 0

        # Worker B's valid Turn gen=2 commits cleanly
        await commit_evaluation_and_memory_atomic(
            student_id="std_fence_1",
            session_id="sess_f1",
            turn_id="turn_fresh_2",
            user_message="a = bq + r",
            eval_res={"is_correct": True, "score": 1.0, "feedback": "Correct!"},
            perf_data={"new_mastery": 0.72},
            pending_quiz_meta={
                "question_id": "qq_f1",
                "quiz_id": "quiz_f1",
                "topic_id": "top_f1",
                "question_text": "State Euclid division lemma.",
            },
            explicit_topic_id="top_f1",
            turn_gen_id=gen_2,
            coordinator=coord,
            session_lease=lease_b,
        )
        async with maker() as s:
            assert (await s.execute(select(func.count(StudentAnswer.id)))).scalar_one() == 1
            assert (await s.execute(select(func.count(EvaluationResult.id)))).scalar_one() == 1
            assert (await s.execute(select(func.count(LearningProgress.id)))).scalar_one() == 1
    finally:
        await engine.dispose()


def test_websocket_disconnect_cleanup_and_reconnect_ownership_transfer(tmp_path):
    db_file = tmp_path / "ws_coord_reconnect.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file}",
        poolclass=NullPool,
        connect_args={"check_same_thread": False},
    )
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    coord = MockVoiceSessionCoordinator(start_time=200.0)

    async def _setup():
        async with engine.begin() as conn:
            await conn.execute(text("PRAGMA foreign_keys=ON;"))
            await conn.run_sync(Base.metadata.create_all)
        now = datetime.now(timezone.utc)
        async with maker() as s:
            async with s.begin():
                s.add(
                    Student(
                        id="std_ws_coord",
                        nickname="Rohan",
                        education_level="school",
                        grade_or_year=9,
                        preferred_language="en-IN",
                        recovery_code_hash="h_ws",
                        parent_acknowledged=1,
                        created_at=now,
                        updated_at=now,
                    )
                )

    asyncio.run(_setup())

    async def _override_get_db():
        async with maker() as s:
            yield s

    app.dependency_overrides[get_db] = _override_get_db
    orig_coord = getattr(app.state, "voice_coordinator", None)
    orig_stt = getattr(app.state, "stt_service", None)
    orig_tts = getattr(app.state, "tts_service", None)

    tok, _ = create_access_token("std_ws_coord")
    try:
        with TestClient(app) as client:
            app.state.voice_coordinator = coord
            app.state.stt_service = MockStreamingSTTAdapter(chunk_delay_ms=1.0)
            app.state.tts_service = MockStreamingTTSAdapter(chunk_delay_ms=1.0)
            hdrs = {"Origin": "http://localhost:5173"}
            with client.websocket_connect("/api/v1/voice/stream", headers=hdrs) as ws1:
                ws1.send_text(json.dumps({"event_type": "auth", "token": tok, "session_id": "sess_reconn"}))
                assert json.loads(ws1.receive_text())["event_type"] == "auth_success"
                lease1 = asyncio.run(coord.get_active_lease("std_ws_coord", "sess_reconn"))
                assert lease1 is not None and lease1.fencing_version == 1

                ws1.send_text(json.dumps({"event_type": "start_turn", "turn_id": "t1", "session_id": "sess_reconn"}))
                ws1.send_text(json.dumps({"event_type": "client_barge_in", "turn_id": "t1", "session_id": "sess_reconn", "reason": "user_stop"}))
                barge_ack = json.loads(ws1.receive_text())
                assert barge_ack["event_type"] == "tts_stream_cancelled"

            # On disconnect, lease is released and barge-in notification was recorded
            assert asyncio.run(coord.get_active_lease("std_ws_coord", "sess_reconn")) is None
            assert any(n.turn_id == "t1" and n.reason == "user_stop" for n in coord.published_barge_ins)

            # Reconnect acquires lease with higher fencing_version == 2
            with client.websocket_connect("/api/v1/voice/stream", headers=hdrs) as ws2:
                ws2.send_text(json.dumps({"event_type": "auth", "token": tok, "session_id": "sess_reconn"}))
                assert json.loads(ws2.receive_text())["event_type"] == "auth_success"
                lease2 = asyncio.run(coord.get_active_lease("std_ws_coord", "sess_reconn"))
                assert lease2 is not None and lease2.fencing_version == 2
    finally:
        app.dependency_overrides.clear()
        app.state.voice_coordinator = orig_coord
        app.state.stt_service = orig_stt
        app.state.tts_service = orig_tts
        asyncio.run(engine.dispose())


def test_distributed_coordinator_mode_fails_closed_without_redis(monkeypatch):
    for mode_val in ("distributed", "redis", "invalid_coord"):
        monkeypatch.setenv("VOICE_COORDINATOR_MODE", mode_val)
        with pytest.raises(CoordinatorConfigurationError):
            get_voice_session_coordinator()

    monkeypatch.setenv("VOICE_COORDINATOR_MODE", "local")
    monkeypatch.setenv("REQUIRE_DISTRIBUTED_VOICE_COORDINATOR", "true")
    with pytest.raises(CoordinatorConfigurationError):
        get_voice_session_coordinator()

    monkeypatch.delenv("REQUIRE_DISTRIBUTED_VOICE_COORDINATOR", raising=False)
    monkeypatch.setenv("VOICE_COORDINATOR_MODE", "mock")
    with pytest.raises(CoordinatorConfigurationError):
        get_voice_session_coordinator(strict=True)
    assert isinstance(get_voice_session_coordinator(strict=False), MockVoiceSessionCoordinator)
