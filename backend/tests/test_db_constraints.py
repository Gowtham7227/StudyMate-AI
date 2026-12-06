import datetime
import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from backend.app.db.models import (
    AudioArtifact,
    ConversationSession,
    ConversationTurn,
    CurriculumSource,
    EvaluationResult,
    Quiz,
    QuizQuestion,
    Student,
    StudentAnswer,
    Subject,
    Topic,
)

@pytest.mark.asyncio
async def test_foreign_keys_pragma_enabled(db_session):
    """Verify that PRAGMA foreign_keys=ON is active on every database connection."""
    res = await db_session.execute(text("PRAGMA foreign_keys;"))
    assert res.scalar() == 1, "Foreign keys must be enabled (1) by default!"

@pytest.mark.asyncio
async def test_valid_school_student(db_session):
    """Verify that valid School student (Class 1-10 with group_stream=None) succeeds."""
    student = Student(
        id="student_school_valid",
        nickname="Arjun",
        education_level="school",
        grade_or_year=8,
        group_stream=None,
        recovery_code_hash="sha256_hash_1",
    )
    db_session.add(student)
    await db_session.commit()

    fetched = await db_session.get(Student, "student_school_valid")
    assert fetched is not None
    assert fetched.education_level == "school"
    assert fetched.grade_or_year == 8
    assert fetched.group_stream is None

@pytest.mark.asyncio
async def test_valid_intermediate_student(db_session):
    """Verify that valid Intermediate student (Year 1 or 2 with group_stream MPC/BiPC) succeeds."""
    student_mpc = Student(
        id="student_inter_mpc",
        nickname="Sneha",
        education_level="intermediate",
        grade_or_year=1,
        group_stream="MPC",
        recovery_code_hash="sha256_hash_2",
    )
    student_bipc = Student(
        id="student_inter_bipc",
        nickname="Varun",
        education_level="intermediate",
        grade_or_year=2,
        group_stream="BiPC",
        recovery_code_hash="sha256_hash_3",
    )
    db_session.add_all([student_mpc, student_bipc])
    await db_session.commit()

    f1 = await db_session.get(Student, "student_inter_mpc")
    f2 = await db_session.get(Student, "student_inter_bipc")
    assert f1.group_stream == "MPC"
    assert f2.group_stream == "BiPC"

@pytest.mark.asyncio
async def test_reject_intermediate_null_stream(db_session):
    """Verify that Intermediate student with group_stream=None is rejected with IntegrityError."""
    student = Student(
        id="student_inter_invalid_null",
        nickname="Rahul",
        education_level="intermediate",
        grade_or_year=1,
        group_stream=None,
        recovery_code_hash="sha256_hash_4",
    )
    db_session.add(student)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

@pytest.mark.asyncio
async def test_reject_school_with_stream(db_session):
    """Verify that School student with group_stream is rejected with IntegrityError."""
    student = Student(
        id="student_school_invalid_stream",
        nickname="Kiran",
        education_level="school",
        grade_or_year=9,
        group_stream="MPC",
        recovery_code_hash="sha256_hash_5",
    )
    db_session.add(student)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

@pytest.mark.asyncio
async def test_reject_school_invalid_class(db_session):
    """Verify that School student with grade out of bounds (12) is rejected with IntegrityError."""
    student = Student(
        id="student_school_invalid_class",
        nickname="Pooja",
        education_level="school",
        grade_or_year=12,
        group_stream=None,
        recovery_code_hash="sha256_hash_6",
    )
    db_session.add(student)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

@pytest.mark.asyncio
async def test_reject_intermediate_invalid_stream(db_session):
    """Verify that Intermediate student with unsupported group (CEC) is rejected with IntegrityError."""
    student = Student(
        id="student_inter_invalid_cec",
        nickname="Anand",
        education_level="intermediate",
        grade_or_year=2,
        group_stream="CEC",
        recovery_code_hash="sha256_hash_7",
    )
    db_session.add(student)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

@pytest.mark.asyncio
async def test_reject_cross_student_turn_insertion(db_session):
    """Verify that Student B cannot insert a turn into Student A's conversation session."""
    s_a = Student(id="sa_1", nickname="Alice", education_level="school", grade_or_year=7, recovery_code_hash="h1")
    s_b = Student(id="sb_1", nickname="Bob", education_level="school", grade_or_year=7, recovery_code_hash="h2")
    sess_a = ConversationSession(id="sess_a1", student_id="sa_1", active_subject="Science", active_topic="Plants")
    db_session.add_all([s_a, s_b, sess_a])
    await db_session.commit()

    # Student B attempts to attach turn to Session A
    bad_turn = ConversationTurn(
        id="turn_bad_1",
        session_id="sess_a1",
        student_id="sb_1",
        role="student",
        agent_name="Tutor",
        user_input="Hello",
        agent_response="Hi",
    )
    db_session.add(bad_turn)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

@pytest.mark.asyncio
async def test_reject_cross_student_quiz_and_audio(db_session):
    """Verify that cross-student quiz answers and audio references are rejected."""
    # 1. Setup Student A and Student B
    s_a = Student(id="sa_2", nickname="Alice", education_level="school", grade_or_year=8, recovery_code_hash="h3")
    s_b = Student(id="sb_2", nickname="Bob", education_level="school", grade_or_year=8, recovery_code_hash="h4")

    # 2. Audio artifact for Student A
    audio_a = AudioArtifact(
        id="aud_a_1",
        student_id="sa_2",
        file_path="/tmp/a.wav",
        mime_type="audio/wav",
        byte_size=1024,
        expires_at=datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1),
    )

    # 3. Curriculum and Quiz for Student B
    src = CurriculumSource(
        id="csrc_1",
        board_or_state="NCERT",
        academic_year="2024",
        textbook_title="Science",
        textbook_edition="2024",
        publication_source="NCERT",
        document_ref="ISBN001",
    )
    sub = Subject(id="csub_1", name="Science", education_level="school")
    top = Topic(
        id="ctop_1",
        source_id="csrc_1",
        subject_id="csub_1",
        grade_or_year=8,
        chapter_number=1,
        chapter_title="Crop Production",
        learning_objectives_json="[]",
    )
    quiz_b = Quiz(id="quiz_b_1", student_id="sb_2", topic_id="ctop_1", difficulty="medium")
    qq_b = QuizQuestion(
        id="qq_b_1",
        quiz_id="quiz_b_1",
        student_id="sb_2",
        question_text="What is sowing?",
        expected_answer="Planting seeds",
        hint="seeds",
        difficulty="medium",
    )

    db_session.add_all([s_a, s_b, audio_a, src, sub, top, quiz_b, qq_b])
    await db_session.commit()

    # Case A: Student B attempts to attach Student A's audio_file_id
    bad_ans = StudentAnswer(
        id="ans_bad_1",
        quiz_id="quiz_b_1",
        question_id="qq_b_1",
        student_id="sb_2",
        transcript="My answer",
        audio_file_id="aud_a_1", # BELONGS TO STUDENT A!
    )
    db_session.add(bad_ans)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

    # Case B: Student A attempts to answer Student B's quiz question
    bad_cross_ans = StudentAnswer(
        id="ans_bad_2",
        quiz_id="quiz_b_1",
        question_id="qq_b_1",
        student_id="sa_2", # STUDENT A answering STUDENT B's quiz
        transcript="Answering Bob's quiz",
        audio_file_id="aud_a_1",
    )
    db_session.add(bad_cross_ans)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

@pytest.mark.asyncio
async def test_safe_audio_deletion_trigger(db_session):
    """Verify that deleting an audio artifact fires trigger to nullify audio_file_id in student_answers."""
    s = Student(id="s_trig", nickname="Deepa", education_level="school", grade_or_year=6, recovery_code_hash="ht")
    aud = AudioArtifact(
        id="aud_trig_1",
        student_id="s_trig",
        file_path="/tmp/t.wav",
        mime_type="audio/wav",
        byte_size=512,
        expires_at=datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1),
    )
    src = CurriculumSource(id="src_t", board_or_state="NCERT", academic_year="2024", textbook_title="Math", textbook_edition="2024", publication_source="NCERT", document_ref="REF")
    sub = Subject(id="sub_t", name="Mathematics", education_level="school")
    top = Topic(id="top_t", source_id="src_t", subject_id="sub_t", grade_or_year=6, chapter_number=1, chapter_title="Numbers", learning_objectives_json="[]")
    q = Quiz(id="q_t", student_id="s_trig", topic_id="top_t", difficulty="easy")
    qq = QuizQuestion(id="qq_t", quiz_id="q_t", student_id="s_trig", question_text="2+2?", expected_answer="4", hint="four", difficulty="easy")
    ans = StudentAnswer(id="ans_t", quiz_id="q_t", question_id="qq_t", student_id="s_trig", transcript="four", audio_file_id="aud_trig_1")

    db_session.add_all([s, aud, src, sub, top, q, qq, ans])
    await db_session.commit()

    # Assert audio_file_id is set
    ans_pre = await db_session.get(StudentAnswer, "ans_t")
    assert ans_pre.audio_file_id == "aud_trig_1"

    # Delete audio artifact -> trigger fires
    await db_session.execute(text("DELETE FROM audio_artifacts WHERE id = 'aud_trig_1'"))
    await db_session.commit()

    # Refresh answer
    db_session.expire_all()
    ans_post = await db_session.get(StudentAnswer, "ans_t")
    assert ans_post is not None
    assert ans_post.audio_file_id is None, "audio_file_id must be safely nullified by trigger!"
    assert ans_post.student_id == "s_trig", "student_id must remain intact!"
