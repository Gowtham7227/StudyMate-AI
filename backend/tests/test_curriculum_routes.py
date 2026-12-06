import pytest
from backend.app.db.seed_curriculum import seed_curriculum


@pytest.mark.asyncio
async def test_my_curriculum_unauthenticated_fails(client):
    """Accessing curriculum without Bearer token must return 401."""
    res = await client.get("/api/v1/curriculum/my-curriculum")
    assert res.status_code == 401


@pytest.mark.asyncio
async def test_get_my_curriculum_class10(client, db_session):
    """Class 10 student receives enrolled Mathematics and Science subjects with verified topics."""
    await seed_curriculum(db_session)

    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "CurriculumStudent10",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "te-IN",
    })
    token = reg_res.json()["access_token"]
    student_id = reg_res.json()["student_id"]

    headers = {"Authorization": f"Bearer {token}"}
    res = await client.get("/api/v1/curriculum/my-curriculum", headers=headers)
    assert res.status_code == 200
    data = res.json()

    assert data["student_id"] == student_id
    assert data["grade_or_year"] == 10
    curriculum = data["curriculum"]
    assert len(curriculum) >= 2  # Math and Science

    subject_names = [s["subject_name"] for s in curriculum]
    assert "Mathematics" in subject_names
    assert "Science" in subject_names

    math_subj = next(s for s in curriculum if s["subject_name"] == "Mathematics")
    topic_titles = [t["chapter_title"] for t in math_subj["topics"]]
    assert "Quadratic Equations" in topic_titles


@pytest.mark.asyncio
async def test_get_my_subjects(client, db_session):
    """Endpoint returns list of enrolled subjects with topic counts."""
    await seed_curriculum(db_session)

    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "SubjectStudent",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "en-IN",
    })
    token = reg_res.json()["access_token"]

    headers = {"Authorization": f"Bearer {token}"}
    res = await client.get("/api/v1/curriculum/subjects", headers=headers)
    assert res.status_code == 200
    data = res.json()

    assert data["total_subjects"] >= 2
    subjects = data["subjects"]
    math_subj = next(s for s in subjects if s["subject_name"] == "Mathematics")
    assert math_subj["topic_count"] >= 1


@pytest.mark.asyncio
async def test_get_subject_topics_success_and_forbidden(client, db_session):
    """Subject topics query succeeds for enrolled subject and rejects out-of-syllabus subject."""
    await seed_curriculum(db_session)

    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "TopicQueryStudent",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "te-IN",
    })
    token = reg_res.json()["access_token"]

    headers = {"Authorization": f"Bearer {token}"}

    # 1. Enrolled School Math subject
    res = await client.get("/api/v1/curriculum/subjects/subj_school_math/topics", headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["subject_id"] == "subj_school_math"
    assert data["subject_name"] == "Mathematics"
    assert any(t["chapter_title"] == "Quadratic Equations" for t in data["topics"])

    # 2. Out-of-syllabus Intermediate Physics subject -> 403 Forbidden
    res_forbidden = await client.get("/api/v1/curriculum/subjects/subj_inter_mpc_phy/topics", headers=headers)
    assert res_forbidden.status_code == 403
    assert "Access denied" in res_forbidden.json()["detail"]


@pytest.mark.asyncio
async def test_get_topic_details_success_and_forbidden(client, db_session):
    """Topic details query succeeds for enrolled topic and rejects out-of-syllabus topic."""
    await seed_curriculum(db_session)

    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "DetailStudent10",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "te-IN",
    })
    token = reg_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Enrolled topic: top_math_10_quad
    res = await client.get("/api/v1/curriculum/topics/top_math_10_quad", headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["id"] == "top_math_10_quad"
    assert data["chapter_title"] == "Quadratic Equations"
    assert data["chapter_title_telugu"] == "వర్గ సమీకరణాలు"
    assert "ax^2" in (data["verified_formulas"] or "")

    # 2. Out-of-syllabus Intermediate topic: top_phy_inter1_motion -> 403
    res_forbidden = await client.get("/api/v1/curriculum/topics/top_phy_inter1_motion", headers=headers)
    assert res_forbidden.status_code == 403
