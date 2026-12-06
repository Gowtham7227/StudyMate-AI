import pytest
from unittest.mock import AsyncMock, MagicMock

from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    WORKFLOW_LLM_BUDGETS,
)
from backend.app.agents.graph import create_agent_graph
from backend.app.agents.quiz import QuizQuestionSchema
from backend.app.services.llm_service import LLMResponse, TokenUsage


def create_concept_remediation_state(**kwargs) -> AgentState:
    """Helper to initialize AgentState with an existing weak concept and no active quiz."""
    state: AgentState = {
        "student_id": "std_rem_test_01",
        "conversation_id": "sess_rem_01",
        "session_id": "sess_rem_01",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "te-IN",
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
        "verified_formulas_json": "D = b^2 - 4ac",
        "learning_objectives_json": '["Discriminant", "Nature of roots"]',
        "weak_concepts": ["Inverted sign in discriminant (b^2 + 4ac instead of b^2 - 4ac)"],
        "user_query": "I struggle with my weak concept of discriminant signs, please help me practice and fix my mistake",
        "user_message": "I struggle with my weak concept of discriminant signs, please help me practice and fix my mistake",
        "conversation_history": [],
        "workflow": "",
        "current_agent": "",
        "hop_count": 0,
        "loop_count": 0,
        "maximum_loop_count": 3,
        "llm_call_count": 0,
        "max_llm_budget": WORKFLOW_LLM_BUDGETS[WorkflowType.CONCEPT_REMEDIATION.value],
        "is_terminal": False,
        "agent_execution_history": [],
        "quiz_question": None,  # No active quiz required!
        "student_answer": None,
        "evaluation_result": None,
        "performance_analysis": None,
        "final_response": "",
        "error": None,
    }
    state.update(kwargs)
    return state


@pytest.mark.asyncio
async def test_workflow_c_concept_remediation_execution_order_and_transitions():
    """
    Workflow C: CONCEPT_REMEDIATION
    Scenario:
    - Student has an existing weak concept.
    - No active quiz is required.
    - Orchestrator identifies remediation intent.
    - Performance Analyst evaluates the weak concept.
    - Teaching Agent provides remedial / prerequisite teaching.
    - Quiz Agent generates a suitable follow-up practice question.
    - Graph terminates safely at END.
    """
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(side_effect=[
        # 1. TeachingAgent remedial lesson
        LLMResponse(
            content="డిస్క్రిమినెంట్ సూత్రం D = b^2 - 4ac. మైనస్ గుర్తును ఎప్పుడూ మర్చిపోకండి...",
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=25),
            latency_ms=100.0,
        ),
        # 2. QuizAgent calibrated follow-up question
        LLMResponse(
            content='{"question_text": "Calculate discriminant for x^2 + 5x + 6 = 0", "expected_answer": "D = 1", "hint": "Use b^2 - 4ac", "difficulty": "easy"}',
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=30),
            latency_ms=110.0,
            parsed_json=QuizQuestionSchema(
                question_text="Calculate discriminant for x^2 + 5x + 6 = 0",
                expected_answer="D = 1",
                hint="Use b^2 - 4ac",
                difficulty="easy",
            ),
        ),
    ])

    graph = create_agent_graph(llm_service=mock_llm)
    state = create_concept_remediation_state()

    result = await graph.ainvoke(state)

    # 1. Intent & Workflow
    assert result["workflow"] == WorkflowType.CONCEPT_REMEDIATION.value

    # 2. Exact node execution order: Orchestrator -> Performance -> Teacher -> Quiz
    history = result.get("agent_execution_history", [])
    agents_run = [entry["agent"] for entry in history]
    assert agents_run == [
        "orchestrator",
        "performance_analyst",
        "teaching_agent",
        "quiz_agent",
    ]

    # 3. Performance Analyst Output
    perf = result.get("performance_analysis")
    assert perf is not None
    assert perf["needs_remediation"] is True
    assert perf["recommended_difficulty"] == "easy"
    assert "Inverted sign in discriminant" in str(perf["weak_concepts"])

    # 4. Teaching Agent Adaptation
    assert result["teaching_method"] in ("remedial", "prerequisite_review")
    assert result["student_understanding_signal"] == "needs_practice"
    assert result["explanation"] is not None

    # 5. Quiz Agent Output & Difficulty Adaptation
    qq = result.get("quiz_question")
    assert qq is not None
    assert qq["difficulty"] == "easy"
    assert "x^2 + 5x + 6 = 0" in qq["question_text"] or "D = 1" in qq["expected_answer"]

    # 6. Budget & Terminal Safe Exit
    assert result["llm_call_count"] <= 2
    assert result["hop_count"] <= 6
    assert mock_llm.generate.call_count == 2


@pytest.mark.asyncio
async def test_workflow_c_student_isolation():
    """Verify Student A and Student B maintain isolated weak-concept remediation states."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(side_effect=[
        LLMResponse(content="Lesson A", model="test", usage=TokenUsage(total_tokens=10), latency_ms=10.0),
        LLMResponse(
            content='{"question_text": "QA", "expected_answer": "A", "hint": "H", "difficulty": "easy"}',
            model="test",
            usage=TokenUsage(total_tokens=10),
            latency_ms=10.0,
            parsed_json=QuizQuestionSchema(question_text="QA", expected_answer="A", hint="H", difficulty="easy"),
        ),
        LLMResponse(content="Lesson B", model="test", usage=TokenUsage(total_tokens=10), latency_ms=10.0),
        LLMResponse(
            content='{"question_text": "QB", "expected_answer": "B", "hint": "H", "difficulty": "easy"}',
            model="test",
            usage=TokenUsage(total_tokens=10),
            latency_ms=10.0,
            parsed_json=QuizQuestionSchema(question_text="QB", expected_answer="B", hint="H", difficulty="easy"),
        ),
    ])

    graph = create_agent_graph(llm_service=mock_llm)

    state_a = create_concept_remediation_state(
        student_id="student_A",
        weak_concepts=["Sign error in mirror formula"],
        active_topic_id="top_phy_10_light",
        active_topic_name="Light – Reflection and Refraction",
        user_message="Help me with my weak concept in mirror formula",
    )
    state_b = create_concept_remediation_state(
        student_id="student_B",
        weak_concepts=["Photosynthesis dark reaction"],
        active_topic_id="top_bio_10_life",
        active_topic_name="Life Processes",
        user_message="Remediate my weak area in dark reactions",
    )

    res_a = await graph.ainvoke(state_a)
    res_b = await graph.ainvoke(state_b)

    assert res_a["student_id"] == "student_A"
    assert res_b["student_id"] == "student_B"
    assert "mirror formula" in str(res_a["weak_concepts"])
    assert "Photosynthesis" in str(res_b["weak_concepts"])
    assert res_a["active_topic_name"] == "Light – Reflection and Refraction"
    assert res_b["active_topic_name"] == "Life Processes"
