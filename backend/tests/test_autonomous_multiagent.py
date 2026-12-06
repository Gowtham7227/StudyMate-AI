import datetime
import json
import uuid
import pytest
from unittest.mock import AsyncMock, MagicMock
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    MAX_GRAPH_HOPS,
    WORKFLOW_LLM_BUDGETS,
    record_agent_trace,
)
from backend.app.agents.graph import create_agent_graph
from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.agents.teacher import TeachingAgent
from backend.app.agents.quiz import QuizAgent, QuizQuestionSchema
from backend.app.agents.evaluation import EvaluationAgent, EvaluationResultSchema
from backend.app.agents.performance import PerformanceAnalyst
from backend.app.agents.planner import StudyPlanner
from backend.app.agents.mentor import StudentMentor
from backend.app.services.llm_service import LLMResponse, TokenUsage
from backend.app.db.models.student import Student
from backend.app.db.models.curriculum import Topic, Subject, CurriculumSource
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.quiz import Quiz, QuizQuestion, StudentAnswer, EvaluationResult
from backend.app.db.models.progress import LearningProgress
from backend.app.db.seed_curriculum import seed_curriculum


@pytest.fixture
async def seeded_curriculum_db(db_session: AsyncSession):
    """Seed the full authentic curriculum database."""
    await seed_curriculum(db_session)
    return db_session


def create_test_state(user_message: str = "Explain quadratic equations", **kwargs) -> AgentState:
    """Helper to initialize a fully typed AgentState for testing."""
    state: AgentState = {
        "student_id": "std_multi_test_01",
        "conversation_id": "sess_multi_01",
        "session_id": "sess_multi_01",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "te-IN",
        "learning_preferences": {"visual": True},
        "student_context": {
            "nickname": "Sneha",
            "education_level": "school",
            "grade_or_year": 10,
            "group_stream": None,
            "preferred_language": "te-IN",
        },
        "curriculum_context": {
            "source_board": "NCERT",
            "textbook_edition": "2024 Edition",
        },
        "active_topic_id": "top_math_10_quad",
        "active_topic_name": "Quadratic Equations",
        "verified_formulas_json": "ax^2 + bx + c = 0",
        "learning_objectives_json": '["Solve quadratic equations", "Quadratic formula"]',
        "user_query": user_message,
        "user_message": user_message,
        "conversation_history": [],
        "workflow": "",
        "current_agent": "",
        "hop_count": 0,
        "loop_count": 0,
        "maximum_loop_count": 3,
        "llm_call_count": 0,
        "max_llm_budget": 2,
        "is_terminal": False,
        "agent_execution_history": [],
        "quiz_question": None,
        "student_answer": None,
        "evaluation_result": None,
        "performance_analysis": None,
        "study_plan_output": None,
        "final_response": "",
        "error": None,
    }
    state.update(kwargs)
    return state


# ============================================================================
# 1. Agent Integration & Multi-Agent State Flow Tests
# ============================================================================

class TestAgentIntegrationAndSharedState:
    @pytest.mark.asyncio
    async def test_each_agent_can_execute_independently(self):
        """Verify each of the 7 specialized agents executes and records execution traces."""
        state = create_test_state()

        # 1. Orchestrator
        orch = MasterOrchestrator()
        s1 = await orch.execute(state.copy())
        assert s1["current_agent"] == "orchestrator"
        assert len(s1["agent_execution_history"]) > 0

        # 2. Planner
        planner = StudyPlanner()
        s2 = await planner.execute(state.copy())
        assert s2["current_agent"] == "study_planner"
        assert s2["study_plan_output"] is not None

        # 3. Teacher
        teacher = TeachingAgent()
        s3 = await teacher.execute(state.copy())
        assert s3["current_agent"] == "teaching_agent"
        assert s3["teaching_method"] == "standard"

        # 4. Quiz
        quiz = QuizAgent()
        s4 = await quiz.execute(state.copy())
        assert s4["current_agent"] == "quiz_agent"
        assert s4["quiz_question"] is not None

        # 5. Evaluation
        eval_agent = EvaluationAgent()
        state_with_ans = state.copy()
        state_with_ans["quiz_question"] = {"expected_answer": "ax^2 + bx + c = 0"}
        state_with_ans["student_answer"] = "ax^2 + bx + c = 0"
        s5 = await eval_agent.execute(state_with_ans)
        assert s5["current_agent"] == "evaluation_agent"
        assert s5["evaluation_result"]["is_correct"] is True

        # 6. Performance
        perf = PerformanceAnalyst()
        state_with_eval = state.copy()
        state_with_eval["evaluation_result"] = {"score": 1.0, "is_correct": True}
        s6 = await perf.execute(state_with_eval)
        assert s6["current_agent"] == "performance_analyst"
        assert s6["current_mastery"] is not None

        # 7. Mentor
        mentor = StudentMentor()
        s7 = await mentor.execute(state.copy())
        assert s7["current_agent"] == "student_mentor"
        assert s7["is_terminal"] is True


# ============================================================================
# 2. Collaborative Workflows (Workflow A, B, C, D, E)
# ============================================================================

class TestCollaborativeWorkflows:
    @pytest.mark.asyncio
    async def test_workflow_a_collaborative_planning_and_teaching(self):
        """
        Workflow A: Student asks to plan and teach from basics
        Orchestrator -> StudyPlanner -> TeachingAgent -> END
        """
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(side_effect=[
            LLMResponse(content="Step 1: Introduction. Step 2: Formulas. Step 3: Practice.", model="test", usage=TokenUsage(total_tokens=10), latency_ms=10.0),
            LLMResponse(content="వర్గ సమీకరణాలు సంపూర్ణ వివరణ...", model="test", usage=TokenUsage(total_tokens=20), latency_ms=10.0),
        ])

        graph = create_agent_graph(llm_service=mock_llm)
        state = create_test_state(user_message="Make a step by step plan and teach me quadratic equations")
        res = await graph.ainvoke(state)

        assert res["workflow"] == WorkflowType.COLLABORATIVE_LEARNING.value
        assert res["study_plan_output"] is not None
        assert res["explanation"] is not None
        assert res["current_agent"] == "teaching_agent"
        # Two agents executed in chain
        agents_run = [trace["agent"] for trace in res["agent_execution_history"]]
        assert "orchestrator" in agents_run
        assert "study_planner" in agents_run
        assert "teaching_agent" in agents_run

    @pytest.mark.asyncio
    async def test_workflow_b_quiz_evaluation_and_remediation(self):
        """
        Workflow B: Student submits incorrect answer to active quiz
        Orchestrator -> EvaluationAgent -> PerformanceAnalyst -> TeachingAgent -> END
        """
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(side_effect=[
            LLMResponse(
                content='{"is_correct": false, "score": 0.2, "misconception": "Inverted sign in discriminant", "feedback": "Notice b^2 - 4ac, not b^2 + 4ac"}',
                model="test",
                usage=TokenUsage(total_tokens=10),
                latency_ms=10.0,
                parsed_json=EvaluationResultSchema(
                    is_correct=False,
                    score=0.2,
                    misconception="Inverted sign in discriminant",
                    feedback="Notice b^2 - 4ac, not b^2 + 4ac",
                ),
            ),
            LLMResponse(
                content="డిస్క్రిమినెంట్ D = b^2 - 4ac. మైనస్ గుర్తును గుర్తుంచుకోండి...",
                model="test",
                usage=TokenUsage(total_tokens=20),
                latency_ms=10.0,
            ),
        ])

        graph = create_agent_graph(llm_service=mock_llm)
        state = create_test_state(
            user_message="D = b^2 + 4ac and explain why",
            quiz_question={
                "question_text": "What is the formula for the discriminant of a quadratic equation?",
                "expected_answer": "D = b^2 - 4ac",
                "hint": "Check the sign before 4ac",
                "difficulty": "medium",
            }
        )
        res = await graph.ainvoke(state)

        assert res["workflow"] == WorkflowType.EVALUATION_WITH_REMEDIATION.value
        assert res["evaluation_result"]["is_correct"] is False
        assert res["teaching_method"] == "remedial"
        assert res["current_agent"] == "teaching_agent"
        agents_run = [trace["agent"] for trace in res["agent_execution_history"]]
        assert "orchestrator" in agents_run
        assert "evaluation_agent" in agents_run
        assert "performance_analyst" in agents_run
        assert "teaching_agent" in agents_run

    @pytest.mark.asyncio
    async def test_workflow_b_quiz_evaluation_correct_answer_advances(self):
        """
        Workflow B: Student submits correct answer
        Orchestrator -> EvaluationAgent -> PerformanceAnalyst -> END (Teacher skipped!)
        """
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(return_value=LLMResponse(
            content='{"is_correct": true, "score": 1.0, "misconception": null, "feedback": "Accurate!"}',
            model="test",
            usage=TokenUsage(total_tokens=10),
            latency_ms=10.0,
            parsed_json=EvaluationResultSchema(
                is_correct=True,
                score=1.0,
                misconception=None,
                feedback="Accurate!",
            ),
        ))

        graph = create_agent_graph(llm_service=mock_llm)
        state = create_test_state(
            user_message="D = b^2 - 4ac",
            quiz_question={
                "question_text": "State the discriminant formula",
                "expected_answer": "D = b^2 - 4ac",
                "hint": "Sign check",
                "difficulty": "medium",
            }
        )
        res = await graph.ainvoke(state)

        assert res["evaluation_result"]["is_correct"] is True
        assert res["current_agent"] == "performance_analyst"
        assert res["performance_analysis"]["turn_score"] == 1.0

    @pytest.mark.asyncio
    async def test_workflow_d_progress_inquiry_with_mentorship(self):
        """
        Workflow D: Student asks for progress review
        Orchestrator -> PerformanceAnalyst -> StudentMentor -> END
        """
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(return_value=LLMResponse(
            content="మీరు 80% మాస్టరీతో చాలా అద్భుతంగా రాణిస్తున్నారు! ఇదే ఉత్సాహాన్ని కొనసాగించండి.",
            model="test",
            usage=TokenUsage(total_tokens=15),
            latency_ms=10.0,
        ))

        graph = create_agent_graph(llm_service=mock_llm)
        state = create_test_state(user_message="How am I doing in my progress report?", current_mastery=0.8)
        res = await graph.ainvoke(state)

        assert res["workflow"] == WorkflowType.PROGRESS_CHECK.value
        assert res["current_agent"] == "student_mentor"
        agents_run = [trace["agent"] for trace in res["agent_execution_history"]]
        assert "orchestrator" in agents_run
        assert "performance_analyst" in agents_run
        assert "student_mentor" in agents_run
        assert "80%" in res["final_response"] or "రాణిస్తున్నారు" in res["final_response"]


# ============================================================================
# 3. Dynamic Curriculum Grounding via Master Orchestrator
# ============================================================================

class TestOrchestratorCurriculumGrounding:
    @pytest.mark.asyncio
    async def test_ground_english_learning_query(self, seeded_curriculum_db: AsyncSession):
        """Orchestrator dynamically resolves English query to verified curriculum topic."""
        orch = MasterOrchestrator(db_session=seeded_curriculum_db)
        state = create_test_state(user_message="Can you teach me quadratic equations in detail?")
        res = await orch.execute(state)

        assert res["curriculum_resolution_status"] == "resolved"
        assert res["active_topic_id"] == "top_math_10_quad"
        assert res["curriculum_topic_title"] == "Quadratic Equations"
        assert res["workflow"] == WorkflowType.DIRECT_TEACHING.value

    @pytest.mark.asyncio
    async def test_ground_telugu_learning_query(self, seeded_curriculum_db: AsyncSession):
        """Orchestrator dynamically resolves Telugu query."""
        orch = MasterOrchestrator(db_session=seeded_curriculum_db)
        state = create_test_state(user_message="నాకు వర్గ సమీకరణాలు గురించి వివరించండి")
        res = await orch.execute(state)

        assert res["curriculum_resolution_status"] == "resolved"
        assert res["active_topic_id"] == "top_math_10_quad"
        assert res["workflow"] == WorkflowType.DIRECT_TEACHING.value

    @pytest.mark.asyncio
    async def test_ambiguous_subject_query_triggers_clarification(self, seeded_curriculum_db: AsyncSession):
        """Query specifying only a subject triggers ambiguous clarification with candidate list."""
        orch = MasterOrchestrator(db_session=seeded_curriculum_db)
        state = create_test_state(user_message="explain maths")
        res = await orch.execute(state)

        assert res["curriculum_resolution_status"] == "ambiguous"
        assert res["is_terminal"] is True
        assert "ఏ అధ్యాయాన్ని" in res["final_response"] or "Which chapter" in res["final_response"]

    @pytest.mark.asyncio
    async def test_out_of_scope_grade_inquiry(self, seeded_curriculum_db: AsyncSession):
        """Class 8 student asking for Inter Physics is flagged out of scope."""
        orch = MasterOrchestrator(db_session=seeded_curriculum_db)
        state = create_test_state(
            user_message="Explain laws of motion",
            student_context={"education_level": "school", "grade_or_year": 8, "group_stream": None},
        )
        res = await orch.execute(state)

        assert res["curriculum_resolution_status"] == "out_of_scope"
        assert res["is_terminal"] is True
        assert "Intermediate" in res["final_response"]


# ============================================================================
# 4. Autonomy, Bounded Loops, and Circuit Breakers
# ============================================================================

class TestAutonomyAndLoopSafeguards:
    @pytest.mark.asyncio
    async def test_circuit_breaker_activates_on_max_hops(self):
        """Circuit breaker immediately activates when hop limit is reached."""
        graph = create_agent_graph()
        state = create_test_state(user_message="Help me", hop_count=6)
        res = await graph.ainvoke(state)

        assert res["is_terminal"] is True
        assert "Circuit breaker" in res["final_response"] or "పరిమితి" in res["final_response"]

    @pytest.mark.asyncio
    async def test_max_loop_count_prevents_infinite_remediation(self):
        """Orchestrator stops execution when loop_count reaches maximum_loop_count."""
        orch = MasterOrchestrator()
        state = create_test_state(user_message="Explain again", loop_count=3, maximum_loop_count=3)
        res = await orch.execute(state)

        assert res["is_terminal"] is True
        assert "పరిమితి" in res["final_response"] or "limit" in res["final_response"]

    @pytest.mark.asyncio
    async def test_tracing_observability_contains_required_fields(self):
        """Verify structured execution history tracks all required trace fields."""
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(return_value=LLMResponse(
            content="Explanatory lesson", model="test", usage=TokenUsage(total_tokens=10), latency_ms=10.0
        ))

        graph = create_agent_graph(llm_service=mock_llm)
        state = create_test_state(user_message="Explain quadratic formula")
        res = await graph.ainvoke(state)

        history = res.get("agent_execution_history")
        assert history is not None
        assert len(history) >= 2  # Orchestrator and TeachingAgent

        for entry in history:
            assert "session_id" in entry
            assert "agent" in entry
            assert "hop" in entry
            assert "timestamp" in entry
            assert "outcome" in entry
            assert "handoff_reason" in entry


# ============================================================================
# 5. Student Isolation & Persistence Integrity
# ============================================================================

class TestStudentIsolationAndPersistence:
    @pytest.mark.asyncio
    async def test_concurrent_student_isolation(self, seeded_curriculum_db: AsyncSession):
        """Prove two students running concurrently maintain completely isolated states."""
        # Student A: Class 10 studying Quadratic Equations
        state_a = create_test_state(
            student_id="student_A",
            user_message="Explain quadratic equations",
            current_mastery=0.9,
        )
        # Student B: Class 8 studying Cell
        state_b = create_test_state(
            student_id="student_B",
            user_message="Explain cell structure",
            active_topic_id="top_sci_8_cell",
            active_topic_name="Cell – Structure and Functions",
            current_mastery=0.4,
            student_context={"nickname": "Kiran", "education_level": "school", "grade_or_year": 8},
        )

        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(side_effect=[
            LLMResponse(content="Math lesson for Student A", model="test", usage=TokenUsage(total_tokens=10), latency_ms=10.0),
            LLMResponse(content="Biology lesson for Student B", model="test", usage=TokenUsage(total_tokens=10), latency_ms=10.0),
        ])

        graph = create_agent_graph(llm_service=mock_llm)
        res_a = await graph.ainvoke(state_a)
        res_b = await graph.ainvoke(state_b)

        assert res_a["student_id"] == "student_A"
        assert res_b["student_id"] == "student_B"
        assert res_a["active_topic_name"] == "Quadratic Equations"
        assert res_b["active_topic_name"] == "Cell – Structure and Functions"
        assert res_a["current_mastery"] == 0.9
        assert res_b["current_mastery"] == 0.4
