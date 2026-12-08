import pytest
from unittest.mock import AsyncMock, MagicMock

from backend.app.agents.state import AgentState, WorkflowType, MAX_GRAPH_HOPS, WORKFLOW_LLM_BUDGETS
from backend.app.agents.graph import create_agent_graph
from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.agents.planner import StudyPlanner
from backend.app.agents.teacher import TeachingAgent
from backend.app.agents.quiz import QuizAgent, QuizQuestionSchema
from backend.app.agents.evaluation import EvaluationAgent, EvaluationResultSchema
from backend.app.agents.performance import PerformanceAnalyst
from backend.app.agents.mentor import StudentMentor
from backend.app.services.llm_service import LLMResponse, TokenUsage

# ========================================================
# Helper Fixtures & State Generators
# ========================================================

def create_base_state(user_message: str = "Hello", **kwargs) -> AgentState:
    """Generate a clean, typed AgentState for testing."""
    state: AgentState = {
        "student_id": "std_test_01",
        "student_context": {
            "nickname": "Sneha",
            "education_level": "school",
            "grade_or_year": 10,
            "group_stream": None,
            "preferred_language": "te-IN",
        },
        "curriculum_context": {
            "board_or_state": "NCERT",
            "textbook_edition": "2024-25",
        },
        "active_topic_id": "top_light_10",
        "active_topic_name": "Light Reflection and Refraction",
        "verified_formulas_json": "1/f = 1/v + 1/u",
        "learning_objectives_json": '["Laws of reflection", "Mirror formula"]',
        "user_message": user_message,
        "conversation_history": [],
        "workflow": "",
        "current_agent": "",
        "hop_count": 0,
        "llm_call_count": 0,
        "max_llm_budget": 1,
        "is_terminal": False,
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

# ========================================================
# 1. Graph Compilation & Basic Routes
# ========================================================

def test_graph_compilation():
    """Verify that the StateGraph compiles cleanly with all 7 agents and safety nodes."""
    graph = create_agent_graph()
    assert graph is not None

@pytest.mark.asyncio
async def test_route_out_of_scope_deterministic():
    """
    Verify out-of-scope requests (e.g. engineering, coding in Python)
    are routed to out_of_scope node deterministically with 0 LLM calls.
    """
    mock_llm = MagicMock()
    graph = create_agent_graph(llm_service=mock_llm)

    state = create_base_state(user_message="Teach me python coding for btech engineering")
    result = await graph.ainvoke(state)

    assert result["workflow"] == WorkflowType.OUT_OF_SCOPE.value
    assert result["llm_call_count"] == 0
    assert mock_llm.generate.call_count == 0
    assert "పాఠశాల" in result["final_response"] or "School" in result["final_response"]
    assert result["is_terminal"] is True
    assert result["hop_count"] <= 2

@pytest.mark.asyncio
async def test_route_direct_teaching():
    """Verify educational questions route to MasterOrchestrator -> TeachingAgent -> END."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content="కాంతి ప్రతిబింబం నియమాలు వివరణ...",
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=40),
        latency_ms=120.0,
    ))

    graph = create_agent_graph(llm_service=mock_llm)
    state = create_base_state(user_message="కాంతి పరావర్తనం గురించి వివరించండి (Explain light reflection)")

    result = await graph.ainvoke(state)

    assert result["workflow"] == WorkflowType.DIRECT_TEACHING.value
    assert result["current_agent"] == "teaching_agent"
    assert result["llm_call_count"] == 1
    assert "కాంతి" in result["final_response"]
    assert result["hop_count"] <= 2

@pytest.mark.asyncio
async def test_route_quiz_generation():
    """Verify quiz triggers route to QuizAgent with schema validation."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"question_text": "What is the mirror formula?", "expected_answer": "1/f = 1/v + 1/u", "hint": "Think about focal length", "difficulty": "medium"}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=50),
        latency_ms=150.0,
        parsed_json=QuizQuestionSchema(
            question_text="What is the mirror formula?",
            expected_answer="1/f = 1/v + 1/u",
            hint="Think about focal length",
            difficulty="medium",
        ),
    ))

    graph = create_agent_graph(llm_service=mock_llm)
    state = create_base_state(user_message="Ask me a quiz question on light")

    result = await graph.ainvoke(state)

    assert result["workflow"] == WorkflowType.QUIZ_GENERATION.value
    assert result["current_agent"] == "quiz_agent"
    assert result["llm_call_count"] == 1
    assert result["quiz_question"] is not None
    assert result["quiz_question"]["expected_answer"] == "1/f = 1/v + 1/u"
    assert "ప్రశ్న" in result["final_response"]

@pytest.mark.asyncio
async def test_route_study_planning():
    """Verify study plan request routes to StudyPlanner."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content="Here is your 45-minute daily study schedule...",
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=60),
        latency_ms=110.0,
    ))

    graph = create_agent_graph(llm_service=mock_llm)
    state = create_base_state(user_message="Create a timetable for my 10th class exams")

    result = await graph.ainvoke(state)

    assert result["workflow"] == WorkflowType.STUDY_PLANNING.value
    assert result["current_agent"] == "study_planner"
    assert result["llm_call_count"] == 1
    assert result["study_plan_output"] is not None

@pytest.mark.asyncio
async def test_route_student_mentorship():
    """Verify stress and motivation queries route to StudentMentor."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content="భయపడవద్దు! మీరు ప్రతిరోజూ 45 నిమిషాలు చదివి 10 నిమిషాలు విశ్రాంతి తీసుకోండి.",
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=45),
        latency_ms=130.0,
    ))

    graph = create_agent_graph(llm_service=mock_llm)
    state = create_base_state(user_message="I feel stressed and tired about my exams, how to focus?")

    result = await graph.ainvoke(state)

    assert result["workflow"] == WorkflowType.STUDENT_MENTORSHIP.value
    assert result["current_agent"] == "student_mentor"
    assert result["llm_call_count"] == 1

# ========================================================
# 2. Evaluation & Multi-Agent Remediation Workflows
# ========================================================

@pytest.mark.asyncio
async def test_evaluation_with_remediation_incorrect_answer():
    """
    Test EVALUATION_WITH_REMEDIATION:
    1. Orchestrator -> 2. EvaluationAgent (diagnoses error) ->
    3. PerformanceAnalyst (updates mastery deterministically) ->
    4. TeachingAgent (delivers targeted remediation).
    """
    mock_llm = MagicMock()
    # 1st call for Evaluation, 2nd call for Remediation
    mock_llm.generate = AsyncMock(side_effect=[
        LLMResponse(
            content='{"is_correct": false, "score": 0.3, "misconception": "Forgot negative sign in magnification", "feedback": "Sign error in mirror formula"}',
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=40),
            latency_ms=100.0,
            parsed_json=EvaluationResultSchema(
                is_correct=False,
                score=0.3,
                misconception="Forgot negative sign in magnification",
                feedback="Sign error in mirror formula",
            ),
        ),
        LLMResponse(
            content="గుర్తుంచుకోండి, అద్దం సూత్రంలో m = -v/u. మైనస్ గుర్తు తప్పనిసరి...",
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=60),
            latency_ms=140.0,
        ),
    ])

    graph = create_agent_graph(llm_service=mock_llm)
    state = create_base_state(
        user_message="m = v/u and explain why it is wrong",
        quiz_question={
            "question_text": "What is the formula for magnification of a spherical mirror?",
            "expected_answer": "m = -v/u",
            "hint": "Don't forget the negative sign",
            "difficulty": "medium",
        }
    )

    result = await graph.ainvoke(state)

    assert result["workflow"] == WorkflowType.EVALUATION_WITH_REMEDIATION.value
    assert result["current_agent"] == "teaching_agent"
    assert result["evaluation_result"]["is_correct"] is False
    assert result["evaluation_result"]["score"] == 0.3
    assert result["performance_analysis"] is not None
    assert result["performance_analysis"]["status"] == "Needs Remediation"
    assert result["llm_call_count"] == 2
    assert mock_llm.generate.call_count == 2
    assert "ఉపాధ్యాయుడి వివరణ" in result["final_response"]

@pytest.mark.asyncio
async def test_evaluation_correct_answer_no_remediation():
    """
    Test EVALUATION_WITH_REMEDIATION when answer is correct:
    Orchestrator -> EvaluationAgent -> PerformanceAnalyst -> END (Teacher skipped!).
    """
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"is_correct": true, "score": 1.0, "misconception": null, "feedback": "Excellent! Perfectly correct."}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=40),
        latency_ms=100.0,
        parsed_json=EvaluationResultSchema(
            is_correct=True,
            score=1.0,
            misconception=None,
            feedback="Excellent! Perfectly correct.",
        ),
    ))

    graph = create_agent_graph(llm_service=mock_llm)
    state = create_base_state(
        user_message="Magnification equals negative v divided by u",
        quiz_question={
            "question_text": "What is the formula for magnification of a spherical mirror?",
            "expected_answer": "m = -v/u",
            "hint": "Negative sign",
            "difficulty": "medium",
        }
    )

    result = await graph.ainvoke(state)

    # When correct, teacher is not invoked, terminating at performance analyst!
    assert result["current_agent"] == "performance_analyst"
    assert result["evaluation_result"]["is_correct"] is True
    assert result["llm_call_count"] == 1
    assert mock_llm.generate.call_count == 1
    assert result["performance_analysis"]["status"] == "Practicing" or "Mastered"

# ========================================================
# 3. Circuit Breaker & Safeguards
# ========================================================

@pytest.mark.asyncio
async def test_circuit_breaker_max_hops():
    """
    Verify that if hop_count reaches MAX_GRAPH_HOPS (6),
    the circuit breaker activates immediately and terminates safely.
    """
    mock_llm = MagicMock()
    graph = create_agent_graph(llm_service=mock_llm)

    # Initialize state already at 6 hops
    state = create_base_state(user_message="Explain something", hop_count=6)
    result = await graph.ainvoke(state)

    assert result["is_terminal"] is True
    assert "Circuit breaker" in result["final_response"] or "పరిమితి" in result["final_response"]
    assert mock_llm.generate.call_count == 0

@pytest.mark.asyncio
async def test_llm_budget_exhaustion_before_request():
    """
    Verify that an agent checks llm_call_count >= max_llm_budget
    BEFORE making an LLM request and returns a safe deterministic response.
    """
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock()

    # Create teaching agent directly with 0 remaining budget
    teacher = TeachingAgent(llm_service=mock_llm)
    state = create_base_state(
        user_message="Explain formula",
        llm_call_count=1,
        max_llm_budget=1,
    )

    result = await teacher.execute(state)

    # LLM must NOT be called
    assert mock_llm.generate.call_count == 0
    assert result["llm_call_count"] == 1
    assert "విషయం" in result["final_response"] or "ఫార్ములా" in result["final_response"]

@pytest.mark.asyncio
async def test_evaluation_remediation_and_quiz_workflow():
    """
    Test EVALUATION_REMEDIATION_AND_QUIZ (5-hop workflow):
    Orchestrator -> EvaluationAgent -> PerformanceAnalyst -> TeachingAgent -> QuizAgent -> END.
    """
    mock_llm = MagicMock()
    # 1. Evaluation call, 2. Teacher remediation call, 3. Quiz re-test call
    mock_llm.generate = AsyncMock(side_effect=[
        LLMResponse(
            content='{"is_correct": false, "score": 0.2, "misconception": "Inverted lens formula", "feedback": "Sign error"}',
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=40),
            latency_ms=90.0,
            parsed_json=EvaluationResultSchema(
                is_correct=False,
                score=0.2,
                misconception="Inverted lens formula",
                feedback="Sign error in lens equation",
            ),
        ),
        LLMResponse(
            content="లెన్స్ సూత్రం 1/f = 1/v - 1/u. అద్దం సూత్రంతో గందరగోళం చెందకండి.",
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=50),
            latency_ms=110.0,
        ),
        LLMResponse(
            content='{"question_text": "What is the sign convention for convex lens focal length?", "expected_answer": "Positive", "hint": "Right of optical center", "difficulty": "easy"}',
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=45),
            latency_ms=100.0,
            parsed_json=QuizQuestionSchema(
                question_text="What is the sign convention for convex lens focal length?",
                expected_answer="Positive",
                hint="Right of optical center",
                difficulty="easy",
            ),
        ),
    ])

    graph = create_agent_graph(llm_service=mock_llm)
    state = create_base_state(
        user_message="1/f = 1/v + 1/u explain and test me again",
        quiz_question={
            "question_text": "State the thin lens formula.",
            "expected_answer": "1/f = 1/v - 1/u",
            "hint": "Minus sign between 1/v and 1/u",
            "difficulty": "medium",
        }
    )

    result = await graph.ainvoke(state)

    assert result["workflow"] == WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value
    assert result["current_agent"] == "quiz_agent"
    assert result["evaluation_result"]["is_correct"] is False
    assert result["llm_call_count"] == 3
    assert mock_llm.generate.call_count == 3
    assert result["quiz_question"]["question_text"] == "What is the sign convention for convex lens focal length?"
    assert result["hop_count"] <= 5
    assert result["hop_count"] < MAX_GRAPH_HOPS

@pytest.mark.asyncio
async def test_all_workflows_terminate_without_cycles():
    """
    Exhaustively execute all supported workflows and prove that each
    terminates cleanly within <= 5 hops without infinite cycles.
    """
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content="Standard response",
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=20),
        latency_ms=50.0,
    ))

    graph = create_agent_graph(llm_service=mock_llm)

    test_scenarios = [
        ("Out of scope query", "Write me a python flask web app", WorkflowType.OUT_OF_SCOPE.value),
        ("Direct teaching query", "Explain photosynthesis in plants", WorkflowType.DIRECT_TEACHING.value),
        ("Study planning query", "Give me a daily study timetable", WorkflowType.STUDY_PLANNING.value),
        ("Student mentorship query", "I feel nervous and overwhelmed about tests", WorkflowType.STUDENT_MENTORSHIP.value),
        ("Quiz generation query", "Start a quiz on biology", WorkflowType.QUIZ_GENERATION.value),
    ]

    for label, msg, expected_wf in test_scenarios:
        state = create_base_state(user_message=msg)
        res = await graph.ainvoke(state)
        assert res["workflow"] == expected_wf, f"Failed on scenario {label}"
        assert res["hop_count"] <= 5, f"Hops exceeded limit on {label}: {res['hop_count']}"
        assert res["hop_count"] < MAX_GRAPH_HOPS


@pytest.mark.asyncio
async def test_agent_error_and_timeout_fallback():
    """Verify that if LLM raises a timeout or fatal error, the agent returns a safe fallback message."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(side_effect=Exception("Gateway Timeout 504"))

    teacher = TeachingAgent(llm_service=mock_llm)
    state = create_base_state(user_message="Explain light", max_llm_budget=2)

    result = await teacher.execute(state)

    assert result["error"] is not None
    assert "TeachingAgent error" in result["error"]
    assert "సాంకేతిక అంతరాయం" in result["final_response"] or "క్షమించండి" in result["final_response"]
