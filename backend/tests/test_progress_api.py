import json
import pytest
from datetime import datetime, timezone, timedelta
from sqlalchemy import select

from backend.app.db.models.curriculum import Topic, Subject, CurriculumSource
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import Quiz, QuizQuestion, StudentAnswer, EvaluationResult
from backend.app.db.seed_curriculum import seed_curriculum


@pytest.mark.asyncio
async def test_progress_summary_unauthenticated_fails(client):
    """Accessing progress summary without Bearer token must return 401."""
    res = await client.get("/api/v1/progress/summary")
    assert res.status_code == 401


@pytest.mark.asyncio
async def test_progress_summary_fresh_student(client, db_session):
    """A newly registered student with zero practices receives a clean default summary."""
    await seed_curriculum(db_session)

    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "FreshStudent",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "te-IN",
    })
    assert reg_res.status_code == 201
    token = reg_res.json()["access_token"]
    student_id = reg_res.json()["student_id"]

    headers = {"Authorization": f"Bearer {token}"}
    res = await client.get("/api/v1/progress/summary", headers=headers)
    assert res.status_code == 200
    data = res.json()

    assert data["student_id"] == student_id
    assert data["student_nickname"] == "FreshStudent"
    assert data["grade_or_year"] == 10
    assert data["overall_mastery"] == 0.0
    assert data["overall_mastery_percentage"] == 0.0
    assert data["total_practice_count"] == 0
    assert data["topics_attempted"] == 0
    assert data["topics_mastered"] == 0
    assert data["topics_needing_revision"] == 0
    assert data["total_curriculum_topics"] >= 3  # Class 10 has 3 verified topics seeded
    assert len(data["subject_breakdown"]) >= 2   # Math and Science
    assert data["weak_topics"] == []
    assert data["recent_activity"] == []


@pytest.mark.asyncio
async def test_progress_summary_with_practice_and_mastery(client, db_session):
    """Validates aggregated mastery calculation, revision flags, and recent activity."""
    await seed_curriculum(db_session)

    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "ActiveStudent",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "en-IN",
    })
    assert reg_res.status_code == 201
    token = reg_res.json()["access_token"]
    student_id = reg_res.json()["student_id"]

    now = datetime.now(timezone.utc)
    one_hour_ago = now - timedelta(hours=1)

    # Topic 1 (Math Quad): High mastery (0.9), 3 practices, mastered
    p1 = LearningProgress(
        student_id=student_id,
        topic_id="top_math_10_quad",
        mastery_score=0.9,
        practice_count=3,
        needs_revision=0,
        last_practiced_at=now,
    )
    # Topic 2 (Sci Light): Low mastery (0.4), 2 practices, needs revision
    p2 = LearningProgress(
        student_id=student_id,
        topic_id="top_sci_10_light",
        mastery_score=0.4,
        practice_count=2,
        needs_revision=1,
        last_practiced_at=one_hour_ago,
    )
    db_session.add_all([p1, p2])
    await db_session.commit()

    headers = {"Authorization": f"Bearer {token}"}
    res = await client.get("/api/v1/progress/summary", headers=headers)
    assert res.status_code == 200
    data = res.json()

    assert data["topics_attempted"] == 2
    assert data["topics_mastered"] == 1
    assert data["topics_needing_revision"] == 1
    assert data["total_practice_count"] == 5
    assert data["overall_mastery"] == 0.65  # (0.9 + 0.4) / 2
    assert data["overall_mastery_percentage"] == 65.0

    # Weak topics must surface top_sci_10_light
    assert len(data["weak_topics"]) == 1
    assert data["weak_topics"][0]["topic_id"] == "top_sci_10_light"
    assert data["weak_topics"][0]["mastery_score"] == 0.4
    assert data["weak_topics"][0]["needs_revision"] is True

    # Recent activity must be ordered newest first (p1, then p2)
    assert len(data["recent_activity"]) == 2
    assert data["recent_activity"][0]["topic_id"] == "top_math_10_quad"
    assert data["recent_activity"][1]["topic_id"] == "top_sci_10_light"

    # Subject breakdown check
    math_subj = next(s for s in data["subject_breakdown"] if s["subject_name"] == "Mathematics")
    assert math_subj["topics_attempted"] == 1
    assert math_subj["topics_mastered"] == 1
    assert math_subj["average_mastery"] == 0.9

    sci_subj = next(s for s in data["subject_breakdown"] if s["subject_name"] == "Science")
    assert sci_subj["topics_attempted"] == 1
    assert sci_subj["topics_mastered"] == 0
    assert sci_subj["topics_needing_revision"] == 1
    assert sci_subj["average_mastery"] == 0.4


@pytest.mark.asyncio
async def test_topic_progress_list(client, db_session):
    """Validates /topics endpoint returns all syllabus topics with status classification."""
    await seed_curriculum(db_session)

    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "ListStudent",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "te-IN",
    })
    token = reg_res.json()["access_token"]
    student_id = reg_res.json()["student_id"]

    # Mark one topic as mastered
    p1 = LearningProgress(
        student_id=student_id,
        topic_id="top_math_10_quad",
        mastery_score=0.85,
        practice_count=4,
        needs_revision=0,
        last_practiced_at=datetime.now(timezone.utc),
    )
    db_session.add(p1)
    await db_session.commit()

    headers = {"Authorization": f"Bearer {token}"}
    res = await client.get("/api/v1/progress/topics", headers=headers)
    assert res.status_code == 200
    data = res.json()

    assert data["total_topics"] >= 3
    topics = data["topics"]

    quad_topic = next(t for t in topics if t["topic_id"] == "top_math_10_quad")
    assert quad_topic["status"] == "mastered"
    assert quad_topic["mastery_score"] == 0.85
    assert quad_topic["practice_count"] == 4
    assert quad_topic["chapter_title_telugu"] == "వర్గ సమీకరణాలు"

    other_topic = next(t for t in topics if t["topic_id"] != "top_math_10_quad")
    assert other_topic["status"] == "not_started"
    assert other_topic["mastery_score"] == 0.0
    assert other_topic["practice_count"] == 0


@pytest.mark.asyncio
async def test_topic_progress_detail_success_with_evaluations(client, db_session):
    """Validates /topics/{topic_id} returns metadata and recent quiz evaluation results."""
    await seed_curriculum(db_session)

    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "DetailStudent",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "te-IN",
    })
    token = reg_res.json()["access_token"]
    student_id = reg_res.json()["student_id"]

    # Add progress
    p = LearningProgress(
        student_id=student_id,
        topic_id="top_math_10_quad",
        mastery_score=0.75,
        practice_count=1,
        needs_revision=0,
        last_practiced_at=datetime.now(timezone.utc),
    )
    # Add quiz, question, answer, and evaluation
    quiz = Quiz(
        student_id=student_id,
        topic_id="top_math_10_quad",
        difficulty="medium",
        score_percentage=75.0,
        status="completed",
    )
    db_session.add_all([p, quiz])
    await db_session.flush()

    question = QuizQuestion(
        quiz_id=quiz.id,
        student_id=student_id,
        question_text="Find the roots of x^2 - 5x + 6 = 0",
        expected_answer="x = 2, 3",
        hint="Try factoring into (x - 2)(x - 3)",
        difficulty="medium",
    )
    db_session.add(question)
    await db_session.flush()

    answer = StudentAnswer(
        quiz_id=quiz.id,
        question_id=question.id,
        student_id=student_id,
        transcript="x = 2 and x = 3",
    )
    db_session.add(answer)
    await db_session.flush()

    ev = EvaluationResult(
        answer_id=answer.id,
        student_id=student_id,
        is_correct=1,
        score=0.75,
        feedback_text="Good job factoring the quadratic.",
        misconceptions_json=json.dumps([]),
    )
    db_session.add(ev)
    await db_session.commit()

    headers = {"Authorization": f"Bearer {token}"}
    res = await client.get("/api/v1/progress/topics/top_math_10_quad", headers=headers)
    assert res.status_code == 200
    data = res.json()

    assert data["topic_id"] == "top_math_10_quad"
    assert data["chapter_title"] == "Quadratic Equations"
    assert data["chapter_title_telugu"] == "వర్గ సమీకరణాలు"
    assert data["mastery_score"] == 0.75
    assert data["status"] == "in_progress"
    assert len(data["recent_evaluations"]) == 1
    assert data["recent_evaluations"][0]["score"] == 0.75
    assert data["recent_evaluations"][0]["is_correct"] is True
    assert data["recent_evaluations"][0]["feedback_text"] == "Good job factoring the quadratic."


@pytest.mark.asyncio
async def test_topic_progress_detail_out_of_syllabus_forbidden(client, db_session):
    """Attempting to access progress for a topic outside the student's enrolled tier returns 403."""
    await seed_curriculum(db_session)

    # Class 10 student attempts to access Intermediate 1st Year Physics topic
    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "SchoolStudent",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "en-IN",
    })
    token = reg_res.json()["access_token"]

    headers = {"Authorization": f"Bearer {token}"}
    res = await client.get("/api/v1/progress/topics/top_phy_inter1_motion", headers=headers)
    assert res.status_code == 403
    assert "Access denied" in res.json()["detail"]


@pytest.mark.asyncio
async def test_student_isolation_in_progress(client, db_session):
    """Progress records of Student A must never leak to Student B."""
    await seed_curriculum(db_session)

    # Student A
    res_a = await client.post("/api/v1/auth/register", json={
        "nickname": "StudentA",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "en-IN",
    })
    token_a = res_a.json()["access_token"]
    student_a_id = res_a.json()["student_id"]

    # Student B
    res_b = await client.post("/api/v1/auth/register", json={
        "nickname": "StudentB",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "te-IN",
    })
    token_b = res_b.json()["access_token"]

    # Add high mastery for Student A
    p_a = LearningProgress(
        student_id=student_a_id,
        topic_id="top_math_10_quad",
        mastery_score=0.98,
        practice_count=10,
        needs_revision=0,
        last_practiced_at=datetime.now(timezone.utc),
    )
    db_session.add(p_a)
    await db_session.commit()

    # Query as Student B
    headers_b = {"Authorization": f"Bearer {token_b}"}
    res_b_summary = await client.get("/api/v1/progress/summary", headers=headers_b)
    assert res_b_summary.status_code == 200
    b_data = res_b_summary.json()

    assert b_data["overall_mastery"] == 0.0
    assert b_data["total_practice_count"] == 0
    assert b_data["topics_mastered"] == 0

    res_b_topic = await client.get("/api/v1/progress/topics/top_math_10_quad", headers=headers_b)
    assert res_b_topic.status_code == 200
    assert res_b_topic.json()["mastery_score"] == 0.0
    assert res_b_topic.json()["practice_count"] == 0
    assert res_b_topic.json()["status"] == "not_started"
    assert res_b_topic.json()["recent_evaluations"] == []


@pytest.mark.asyncio
async def test_progress_summary_and_topics_include_adaptive_and_confidence_signals(client, db_session):
    """Summary & topics expose Phase C1 confidence/status & Phase C2 recommendation without fabricating insufficient accuracy."""
    await seed_curriculum(db_session)

    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "AdaptiveDashStudent",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "en-IN",
    })
    assert reg_res.status_code == 201
    token = reg_res.json()["access_token"]
    student_id = reg_res.json()["student_id"]
    headers = {"Authorization": f"Bearer {token}"}

    # Seed 1 evaluated answer on Quadratic Equations -> insufficient_evidence
    now = datetime.now(timezone.utc)
    quiz = Quiz(
        id="qz_dash_1",
        student_id=student_id,
        topic_id="top_math_10_quad",
        difficulty="easy",
        created_at=now,
    )
    qq = QuizQuestion(
        id="qq_dash_1",
        quiz_id="qz_dash_1",
        student_id=student_id,
        question_text="What is discriminant?",
        expected_answer="b^2 - 4ac",
        hint="Check quadratic formula.",
        difficulty="easy",
    )
    ans = StudentAnswer(
        id="ans_dash_1",
        quiz_id="qz_dash_1",
        question_id="qq_dash_1",
        student_id=student_id,
        transcript="b^2 - 4ac",
        submitted_at=now,
    )
    ev = EvaluationResult(
        id="eval_dash_1",
        answer_id="ans_dash_1",
        student_id=student_id,
        is_correct=1,
        score=1.0,
        feedback_text="Correct!",
        evaluated_at=now,
    )
    db_session.add_all([quiz, qq, ans, ev])
    await db_session.commit()

    sum_res = await client.get("/api/v1/progress/summary", headers=headers)
    assert sum_res.status_code == 200
    sdata = sum_res.json()
    assert sdata["questions_answered"] == 1
    assert sdata["evaluated_questions"] == 1
    assert sdata["has_sufficient_evidence"] is False
    # Never fabricate aggregate accuracy from < 3 attempts
    assert sdata["overall_accuracy"] is None
    assert sdata["overall_accuracy_percentage"] is None
    assert sdata["overall_evidence_level"] == "insufficient"
    assert sdata["adaptive_recommendation"] is not None
    assert sdata["adaptive_recommendation"]["difficulty"] == "easy"
    assert "internal_explanation" not in sdata["adaptive_recommendation"]

    top_res = await client.get("/api/v1/progress/topics", headers=headers)
    assert top_res.status_code == 200
    quad_topic = next(t for t in top_res.json()["topics"] if t["topic_id"] == "top_math_10_quad")
    assert quad_topic["knowledge_status"] == "insufficient_evidence"
    assert quad_topic["evidence_level"] == "insufficient"
    assert quad_topic["confidence_score"] == 0.15
    assert quad_topic["evaluated_questions"] == 1
