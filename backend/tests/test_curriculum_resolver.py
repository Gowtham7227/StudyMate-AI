import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from backend.app.db.models.curriculum import Topic, Subject, CurriculumSource, TopicStreamMapping
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.curriculum_service import CurriculumService
from backend.app.services.curriculum_resolver import (
    CurriculumTopicResolver,
    TopicResolutionResult,
    normalize_query_text,
    extract_core_topic_phrase,
)


@pytest.fixture
async def seeded_curriculum_db(db_session: AsyncSession):
    """Seed the full authentic curriculum database with 15 topics, 137+ aliases, and cross-stream mappings."""
    await seed_curriculum(db_session)
    return db_session


# ============================================================================
# 1. Query Normalization & Tokenization Unit Tests
# ============================================================================

class TestQueryNormalizationAndTokenization:
    def test_normalize_query_text(self):
        assert normalize_query_text("  QUadratic   Equations!!  ") == "quadratic equations"
        assert normalize_query_text("Newton's--Laws; of: Motion??") == "newton s laws of motion"
        assert normalize_query_text("   వర్గ   సమీకరణాలు...  ") == "వర్గ సమీకరణాలు"

    def test_extract_core_topic_phrase_english(self):
        assert extract_core_topic_phrase("Can you please explain quadratic equations in detail?") == "quadratic equations"
        assert extract_core_topic_phrase("teach me about cell structure and functions") == "cell structure and functions"
        assert extract_core_topic_phrase("i want to study laws of motion for exams") == "laws of motion"
        assert extract_core_topic_phrase("test me on chemical reactions") == "chemical reactions"

    def test_extract_core_topic_phrase_telugu(self):
        assert extract_core_topic_phrase("నాకు వర్గ సమీకరణాలు గురించి వివరించండి") == "వర్గ సమీకరణాలు"
        assert extract_core_topic_phrase("పరమాణు నిర్మాణం పాఠం నేర్పించండి") == "పరమాణు నిర్మాణం"
        assert extract_core_topic_phrase("చలనం సూత్రాలు వివరణ ఇవ్వండి") == "చలనం"

    def test_extract_core_topic_phrase_tanglish(self):
        assert extract_core_topic_phrase("quadratic equations explain cheyyi") == "quadratic equations"
        assert extract_core_topic_phrase("vargasameekaranalu gurinchi cheppandi") == "vargasameekaranalu"
        assert extract_core_topic_phrase("laws of motion ante enti") == "laws of motion"


# ============================================================================
# 2. Multilingual Topic Resolution Tests (en-IN, te-IN, tanglish)
# ============================================================================

class TestMultilingualResolution:
    @pytest.mark.asyncio
    async def test_resolve_english_exact_alias(self, seeded_curriculum_db: AsyncSession):
        student_ctx = {"education_level": "school", "grade_or_year": 10, "group_stream": None}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="Can you please explain quadratic equations?",
            student_context=student_ctx,
        )
        assert result.status == "resolved"
        assert result.topic_id == "top_math_10_quad"
        assert result.topic_title == "Quadratic Equations"
        assert result.matched_language in ["en-IN", "en"]
        assert result.confidence >= 0.90
        assert result.clarification_required is False

    @pytest.mark.asyncio
    async def test_resolve_telugu_exact_alias(self, seeded_curriculum_db: AsyncSession):
        student_ctx = {"education_level": "school", "grade_or_year": 10, "group_stream": None}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="నాకు వర్గ సమీకరణాలు గురించి చెప్పండి",
            student_context=student_ctx,
        )
        assert result.status == "resolved"
        assert result.topic_id == "top_math_10_quad"
        assert result.chapter_title_telugu == "వర్గ సమీకరణాలు"
        assert result.matched_language == "te-IN"
        assert result.confidence >= 0.90
        assert result.clarification_required is False

    @pytest.mark.asyncio
    async def test_resolve_tanglish_alias(self, seeded_curriculum_db: AsyncSession):
        student_ctx = {"education_level": "school", "grade_or_year": 10, "group_stream": None}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="vargasameekaranalu explain cheyyi",
            student_context=student_ctx,
        )
        assert result.status == "resolved"
        assert result.topic_id == "top_math_10_quad"
        assert result.confidence >= 0.90

    @pytest.mark.asyncio
    async def test_resolve_with_punctuations_and_noise(self, seeded_curriculum_db: AsyncSession):
        student_ctx = {"education_level": "school", "grade_or_year": 10, "group_stream": None}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="  *** QUADRATIC --- EQUATIONS ???  ",
            student_context=student_ctx,
        )
        assert result.status == "resolved"
        assert result.topic_id == "top_math_10_quad"


# ============================================================================
# 3. Education Tier & Grade Scoping Tests (Classes 8-10, Inter 1 & 2)
# ============================================================================

class TestEducationTierScoping:
    @pytest.mark.asyncio
    async def test_class_8_scoping(self, seeded_curriculum_db: AsyncSession):
        # Class 8 Science
        res_cell = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="Cell structure and functions",
            student_context={"education_level": "school", "grade_or_year": 8, "group_stream": None},
        )
        assert res_cell.status == "resolved"
        assert res_cell.topic_id == "top_sci_8_cell"

        # Class 8 Math
        res_linear = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="linear equations in one variable",
            student_context={"education_level": "school", "grade_or_year": 8, "group_stream": None},
        )
        assert res_linear.status == "resolved"
        assert res_linear.topic_id == "top_math_8_linear"

    @pytest.mark.asyncio
    async def test_class_9_scoping(self, seeded_curriculum_db: AsyncSession):
        # Class 9 Science
        res_motion = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="Explain Motion chapter",
            student_context={"education_level": "school", "grade_or_year": 9, "group_stream": None},
        )
        assert res_motion.status == "resolved"
        assert res_motion.topic_id == "top_sci_9_motion"

        # Class 9 Math
        res_poly = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="polynomials",
            student_context={"education_level": "school", "grade_or_year": 9, "group_stream": None},
        )
        assert res_poly.status == "resolved"
        assert res_poly.topic_id == "top_math_9_poly"

    @pytest.mark.asyncio
    async def test_class_10_scoping(self, seeded_curriculum_db: AsyncSession):
        # Class 10 Science - Chemical Reactions
        res_chem = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="chemical reactions and equations",
            student_context={"education_level": "school", "grade_or_year": 10, "group_stream": None},
        )
        assert res_chem.status == "resolved"
        assert res_chem.topic_id == "top_sci_10_chem"

        # Class 10 Science - Light
        res_light = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="light reflection and refraction",
            student_context={"education_level": "school", "grade_or_year": 10, "group_stream": None},
        )
        assert res_light.status == "resolved"
        assert res_light.topic_id == "top_sci_10_light"

    @pytest.mark.asyncio
    async def test_inter_mpc_scoping(self, seeded_curriculum_db: AsyncSession):
        # Inter 1st Year MPC - Physics
        res_phy = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="laws of motion",
            student_context={"education_level": "intermediate", "grade_or_year": 1, "group_stream": "MPC"},
        )
        assert res_phy.status == "resolved"
        assert res_phy.topic_id == "top_phy_inter1_motion"

        # Inter 1st Year MPC - Chemistry
        res_chem = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="atomic structure",
            student_context={"education_level": "intermediate", "grade_or_year": 1, "group_stream": "MPC"},
        )
        assert res_chem.status == "resolved"
        assert res_chem.topic_id == "top_chem_inter1_atomic"

        # Inter 2nd Year MPC - Mathematics (Circle)
        res_circle = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="circle",
            student_context={"education_level": "intermediate", "grade_or_year": 2, "group_stream": "MPC"},
        )
        assert res_circle.status == "resolved"
        assert res_circle.topic_id == "top_math_inter2_circle"

        # Inter 2nd Year MPC - Physics (Electric Charges)
        res_charges = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="electric charges and fields",
            student_context={"education_level": "intermediate", "grade_or_year": 2, "group_stream": "MPC"},
        )
        assert res_charges.status == "resolved"
        assert res_charges.topic_id == "top_phy_inter2_charges"

    @pytest.mark.asyncio
    async def test_inter_bipc_scoping(self, seeded_curriculum_db: AsyncSession):
        # Inter 1st Year BiPC - Botany
        res_bot = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="the living world",
            student_context={"education_level": "intermediate", "grade_or_year": 1, "group_stream": "BiPC"},
        )
        assert res_bot.status == "resolved"
        assert res_bot.topic_id == "top_bot_inter1_living"

        # Inter 1st Year BiPC - Zoology
        res_zoo = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="diversity of living world",
            student_context={"education_level": "intermediate", "grade_or_year": 1, "group_stream": "BiPC"},
        )
        assert res_zoo.status == "resolved"
        assert res_zoo.topic_id == "top_zoo_inter1_diversity"

        # Inter 2nd Year BiPC - Botany
        res_bot2 = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="transport in plants",
            student_context={"education_level": "intermediate", "grade_or_year": 2, "group_stream": "BiPC"},
        )
        assert res_bot2.status == "resolved"
        assert res_bot2.topic_id == "top_bot_inter2_transport"

        # Inter 2nd Year BiPC - Zoology
        res_zoo2 = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="human reproduction",
            student_context={"education_level": "intermediate", "grade_or_year": 2, "group_stream": "BiPC"},
        )
        assert res_zoo2.status == "resolved"
        assert res_zoo2.topic_id == "top_zoo_inter2_human_rep"


# ============================================================================
# 4. Cross-Stream Mapping Tests (Intermediate Shared Physics & Chemistry)
# ============================================================================

class TestCrossStreamMapping:
    @pytest.mark.asyncio
    async def test_bipc_access_shared_physics_inter1(self, seeded_curriculum_db: AsyncSession):
        # BiPC student should successfully resolve shared Physics topic
        student_ctx = {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "BiPC"}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="Explain Laws of Motion",
            student_context=student_ctx,
        )
        assert result.status == "resolved"
        assert result.topic_id == "top_phy_inter1_motion"
        assert result.confidence >= 0.90

    @pytest.mark.asyncio
    async def test_bipc_access_shared_chemistry_inter1(self, seeded_curriculum_db: AsyncSession):
        # BiPC student should successfully resolve shared Chemistry topic in Telugu
        student_ctx = {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "BiPC"}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="పరమాణు నిర్మాణం గురించి చెప్పండి",
            student_context=student_ctx,
        )
        assert result.status == "resolved"
        assert result.topic_id == "top_chem_inter1_atomic"
        assert result.chapter_title_telugu == "పరమాణు నిర్మాణం"

    @pytest.mark.asyncio
    async def test_bipc_access_shared_physics_inter2(self, seeded_curriculum_db: AsyncSession):
        # BiPC 2nd Year student should successfully resolve shared Physics 2nd Year topic
        student_ctx = {"education_level": "intermediate", "grade_or_year": 2, "group_stream": "BiPC"}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="electric charges and fields",
            student_context=student_ctx,
        )
        assert result.status == "resolved"
        assert result.topic_id == "top_phy_inter2_charges"

    @pytest.mark.asyncio
    async def test_bipc_cannot_access_mpc_math(self, seeded_curriculum_db: AsyncSession):
        # BiPC student asking for Math (Circle) should NOT be resolved, should be out_of_scope
        student_ctx = {"education_level": "intermediate", "grade_or_year": 2, "group_stream": "BiPC"}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="circle",
            student_context=student_ctx,
        )
        assert result.status == "out_of_scope"
        assert result.topic_id == "top_math_inter2_circle"
        assert "MPC" in result.reason

    @pytest.mark.asyncio
    async def test_mpc_cannot_access_bipc_botany(self, seeded_curriculum_db: AsyncSession):
        # MPC student asking for Botany (The Living World) should NOT be resolved, should be out_of_scope
        student_ctx = {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "MPC"}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="the living world",
            student_context=student_ctx,
        )
        assert result.status == "out_of_scope"
        assert result.topic_id == "top_bot_inter1_living"
        assert "BiPC" in result.reason


# ============================================================================
# 5. Generic Subject Queries (Clarification Required)
# ============================================================================

class TestGenericSubjectClarification:
    @pytest.mark.asyncio
    async def test_generic_physics_query_inter1(self, seeded_curriculum_db: AsyncSession):
        student_ctx = {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "MPC"}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="teach me physics",
            student_context=student_ctx,
        )
        assert result.status == "ambiguous"
        assert result.clarification_required is True
        assert result.subject_name == "Physics"
        assert len(result.candidate_topics) > 0
        candidate_ids = [c["topic_id"] for c in result.candidate_topics]
        assert "top_phy_inter1_motion" in candidate_ids

    @pytest.mark.asyncio
    async def test_generic_maths_query_class10(self, seeded_curriculum_db: AsyncSession):
        student_ctx = {"education_level": "school", "grade_or_year": 10, "group_stream": None}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="explain maths",
            student_context=student_ctx,
        )
        assert result.status == "ambiguous"
        assert result.clarification_required is True
        assert result.subject_name == "Mathematics"
        candidate_ids = [c["topic_id"] for c in result.candidate_topics]
        assert "top_math_10_quad" in candidate_ids

    @pytest.mark.asyncio
    async def test_generic_subject_query_telugu(self, seeded_curriculum_db: AsyncSession):
        student_ctx = {"education_level": "school", "grade_or_year": 10, "group_stream": None}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="గణితం",
            student_context=student_ctx,
        )
        assert result.status == "ambiguous"
        assert result.clarification_required is True
        assert result.subject_name == "Mathematics"


# ============================================================================
# 6. Out-of-Scope / Cross-Tier Query Tests
# ============================================================================

class TestOutOfScopeQueries:
    @pytest.mark.asyncio
    async def test_class_8_asking_inter_physics(self, seeded_curriculum_db: AsyncSession):
        # Class 8 student asking for Inter 1st Year Physics topic
        student_ctx = {"education_level": "school", "grade_or_year": 8, "group_stream": None}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="laws of motion",
            student_context=student_ctx,
        )
        assert result.status == "out_of_scope"
        assert result.topic_id == "top_phy_inter1_motion"
        assert result.grade_or_year == 1
        assert "Intermediate" in result.reason

    @pytest.mark.asyncio
    async def test_class_8_asking_inter_math(self, seeded_curriculum_db: AsyncSession):
        # Class 8 student asking for Inter 2nd Year Circle topic
        student_ctx = {"education_level": "school", "grade_or_year": 8, "group_stream": None}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="circle",
            student_context=student_ctx,
        )
        assert result.status == "out_of_scope"
        assert result.topic_id == "top_math_inter2_circle"

    @pytest.mark.asyncio
    async def test_inter_bipc_asking_class_8_math(self, seeded_curriculum_db: AsyncSession):
        # Inter 1st Year student asking for Class 8 linear equations
        student_ctx = {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "BiPC"}
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="linear equations in one variable",
            student_context=student_ctx,
        )
        assert result.status == "out_of_scope"
        assert result.topic_id == "top_math_8_linear"
        assert "School" in result.reason


# ============================================================================
# 7. Safety, Empty, and Unrelated Query Tests
# ============================================================================

class TestSafetyAndNegativeCases:
    @pytest.mark.asyncio
    async def test_empty_query(self, seeded_curriculum_db: AsyncSession):
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="   ",
            student_context={"education_level": "school", "grade_or_year": 10},
        )
        assert result.status == "not_found"
        assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_unrelated_general_knowledge_query(self, seeded_curriculum_db: AsyncSession):
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="What is the capital of France and Eiffel tower?",
            student_context={"education_level": "school", "grade_or_year": 10, "group_stream": None},
        )
        assert result.status == "not_found"
        assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_unrelated_crypto_query(self, seeded_curriculum_db: AsyncSession):
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="Tell me about bitcoin blockchain mining",
            student_context={"education_level": "intermediate", "grade_or_year": 1, "group_stream": "MPC"},
        )
        assert result.status == "not_found"

    @pytest.mark.asyncio
    async def test_missing_student_profile(self, seeded_curriculum_db: AsyncSession):
        result = await CurriculumTopicResolver.resolve_topic(
            session=seeded_curriculum_db,
            query="Quadratic equations",
            student_context={},
        )
        assert result.status == "not_found"
        assert "missing or invalid" in result.reason


# ============================================================================
# 8. Dual Source Attribution Tests
# ============================================================================

class TestDualSourceAttribution:
    @pytest.mark.asyncio
    async def test_school_dual_source_attribution(self, seeded_curriculum_db: AsyncSession):
        # School topics must attribute NCERT as source and SCERT Telangana as translation source
        stmt = (
            select(Topic)
            .join(Subject, Topic.subject_id == Subject.id)
            .where(Subject.education_level == "school")
        )
        res = await seeded_curriculum_db.execute(stmt)
        school_topics = list(res.scalars().all())

        assert len(school_topics) >= 7
        for topic in school_topics:
            t = await CurriculumService.get_topic_by_id(seeded_curriculum_db, topic.id)
            assert t is not None
            assert t.source is not None
            assert "NCERT" in t.source.board_or_state
            assert t.translation_source is not None
            assert "SCERT Telangana" in t.translation_source.board_or_state

    @pytest.mark.asyncio
    async def test_inter_dual_source_attribution(self, seeded_curriculum_db: AsyncSession):
        # Intermediate topics must attribute Board (TSBIE/BIEAP) and Telugu Akademi as publication/translation sources
        stmt = (
            select(Topic)
            .join(Subject, Topic.subject_id == Subject.id)
            .where(Subject.education_level == "intermediate")
        )
        res = await seeded_curriculum_db.execute(stmt)
        inter_topics = list(res.scalars().all())

        assert len(inter_topics) >= 8
        for topic in inter_topics:
            t = await CurriculumService.get_topic_by_id(seeded_curriculum_db, topic.id)
            assert t is not None
            assert t.source is not None
            assert "Intermediate" in t.source.board_or_state or "TSBIE" in t.source.board_or_state
            assert "Telugu Akademi" in t.source.publication_source
            assert t.translation_source is not None
            assert "Telugu Akademi" in t.translation_source.publication_source


# ============================================================================
# 9. CurriculumService Topic Alignment Tests
# ============================================================================

class TestCurriculumServiceAlignment:
    @pytest.mark.asyncio
    async def test_validate_topic_alignment_with_db_students(self, seeded_curriculum_db: AsyncSession):
        # Create student profiles in database
        bipc_student = Student(
            id="stud_bipc_test",
            nickname="BiPC Test Student",
            recovery_code_hash="dummy_hash_bipc_001",
            education_level="intermediate",
            grade_or_year=1,
            group_stream="BiPC",
        )
        mpc_student = Student(
            id="stud_mpc_test",
            nickname="MPC Test Student",
            recovery_code_hash="dummy_hash_mpc_001",
            education_level="intermediate",
            grade_or_year=1,
            group_stream="MPC",
        )
        school_student = Student(
            id="stud_school_test",
            nickname="School Test Student",
            recovery_code_hash="dummy_hash_sch_001",
            education_level="school",
            grade_or_year=8,
            group_stream=None,
        )
        seeded_curriculum_db.add_all([bipc_student, mpc_student, school_student])
        await seeded_curriculum_db.commit()

        # BiPC student with shared Physics topic -> True
        assert await CurriculumService.validate_topic_alignment(
            seeded_curriculum_db, student_id="stud_bipc_test", topic_id="top_phy_inter1_motion"
        ) is True

        # BiPC student with shared Chemistry topic -> True
        assert await CurriculumService.validate_topic_alignment(
            seeded_curriculum_db, student_id="stud_bipc_test", topic_id="top_chem_inter1_atomic"
        ) is True

        # BiPC student with MPC Math topic -> False
        assert await CurriculumService.validate_topic_alignment(
            seeded_curriculum_db, student_id="stud_bipc_test", topic_id="top_math_inter2_circle"
        ) is False

        # MPC student with BiPC Botany topic -> False
        assert await CurriculumService.validate_topic_alignment(
            seeded_curriculum_db, student_id="stud_mpc_test", topic_id="top_bot_inter1_living"
        ) is False

        # MPC student with shared Physics topic -> True
        assert await CurriculumService.validate_topic_alignment(
            seeded_curriculum_db, student_id="stud_mpc_test", topic_id="top_phy_inter1_motion"
        ) is True

        # School student with Class 8 Science -> True
        assert await CurriculumService.validate_topic_alignment(
            seeded_curriculum_db, student_id="stud_school_test", topic_id="top_sci_8_cell"
        ) is True

        # School student with Class 10 Math -> False
        assert await CurriculumService.validate_topic_alignment(
            seeded_curriculum_db, student_id="stud_school_test", topic_id="top_math_10_quad"
        ) is False
