import pytest
from unittest.mock import AsyncMock, MagicMock

from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    WORKFLOW_LLM_BUDGETS,
)
from backend.app.agents.graph import create_agent_graph
from backend.app.services.llm_service import LLMResponse, TokenUsage


def create_study_planning_mentor_state(**kwargs) -> AgentState:
    """Helper to initialize AgentState for Workflow E testing."""
    state: AgentState = {
        "student_id": "std_plan_mentor_01",
        "conversation_id": "sess_plan_mentor_01",
        "session_id": "sess_plan_mentor_01",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": None,
        "preferred_language": "te-IN",
        "student_context": {
            "nickname": "Ananya",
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
        "user_query": "Please make a daily study plan for my board exams with mentor guidance and study tips",
        "user_message": "Please make a daily study plan for my board exams with mentor guidance and study tips",
        "conversation_history": [],
        "workflow": "",
        "current_agent": "",
        "hop_count": 0,
        "loop_count": 0,
        "maximum_loop_count": 3,
        "llm_call_count": 0,
        "max_llm_budget": WORKFLOW_LLM_BUDGETS[WorkflowType.STUDY_PLANNING_WITH_MENTOR.value],
        "is_terminal": False,
        "agent_execution_history": [],
        "study_plan_output": None,
        "learning_plan": None,
        "final_response": "",
        "error": None,
    }
    state.update(kwargs)
    return state


@pytest.mark.asyncio
async def test_workflow_e_planner_to_mentor_handoff_and_combined_response():
    """
    Workflow E: STUDY_PLANNING_WITH_MENTOR
    Scenario:
    - Student requests a personalized study plan with mentor guidance.
    - Orchestrator routes to Study Planner.
    - Planner generates study schedule.
    - Mentor receives the schedule and adds habit / motivational guidance.
    - Combined response is returned and terminal state is reached.
    """
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(side_effect=[
        # 1. StudyPlanner response
        LLMResponse(
            content="### 📅 45-Minute Daily Study Schedule\n- Session 1 (45m): Math\n- Session 2 (45m): Science",
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=30),
            latency_ms=100.0,
        ),
        # 2. StudentMentor response
        LLMResponse(
            content="ప్రతి 45 నిమిషాల తర్వాత 10 నిమిషాల విరామం తీసుకోండి. నీరు తాగుతూ విశ్రాంతిగా చదవండి!",
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=25),
            latency_ms=90.0,
        ),
    ])

    graph = create_agent_graph(llm_service=mock_llm)
    state = create_study_planning_mentor_state()

    result = await graph.ainvoke(state)

    # 1. Verify Workflow classification
    assert result["workflow"] == WorkflowType.STUDY_PLANNING_WITH_MENTOR.value

    # 2. Verify exact agent execution sequence
    history = result.get("agent_execution_history", [])
    agents_run = [entry["agent"] for entry in history]
    assert agents_run == ["orchestrator", "study_planner", "student_mentor"]

    # 3. Verify Study Plan persistence in state
    assert result["study_plan_output"] is not None
    assert "Daily Study Schedule" in result["study_plan_output"]["plan_text"]
    assert result["learning_plan"] is not None

    # 4. Verify Combined Final Response contains BOTH plan and mentor guidance
    final_text = result["final_response"]
    assert "Daily Study Schedule" in final_text
    assert "మెంటార్ సలహా" in final_text or "విరామం" in final_text

    # 5. Verify Terminal State & Governance
    assert result["is_terminal"] is True
    assert result["current_agent"] == "student_mentor"
    assert result["llm_call_count"] == 2
    assert result["hop_count"] <= 6
    assert mock_llm.generate.call_count == 2


@pytest.mark.asyncio
async def test_workflow_e_deterministic_fallback():
    """Verify Workflow E executes gracefully and produces a combined response without LLM service."""
    graph = create_agent_graph(llm_service=None)
    state = create_study_planning_mentor_state(
        user_message="I need a study plan with guidance and tips",
    )

    result = await graph.ainvoke(state)

    assert result["workflow"] == WorkflowType.STUDY_PLANNING_WITH_MENTOR.value
    agents_run = [e["agent"] for e in result["agent_execution_history"]]
    assert agents_run == ["orchestrator", "study_planner", "student_mentor"]
    assert result["is_terminal"] is True

    # Both plan template and mentor advice must be present
    final_text = result["final_response"]
    assert "45-Minute Block Plan" in final_text
    assert "మెంటార్ సలహా" in final_text or "విరామం" in final_text


@pytest.mark.asyncio
async def test_workflow_e_student_isolation():
    """Verify Student A and Student B receive distinct grade-appropriate study plans and guidance."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(side_effect=[
        LLMResponse(content="Plan for 10th Class Student A", model="test", usage=TokenUsage(total_tokens=10), latency_ms=10.0),
        LLMResponse(content="Mentor Advice for Student A", model="test", usage=TokenUsage(total_tokens=10), latency_ms=10.0),
        LLMResponse(content="Plan for Inter MPC Student B", model="test", usage=TokenUsage(total_tokens=10), latency_ms=10.0),
        LLMResponse(content="Mentor Advice for Student B", model="test", usage=TokenUsage(total_tokens=10), latency_ms=10.0),
    ])

    graph = create_agent_graph(llm_service=mock_llm)

    state_a = create_study_planning_mentor_state(
        student_id="student_10th",
        student_context={"nickname": "Kiran", "education_level": "school", "grade_or_year": 10},
        user_message="Study plan with guidance for 10th board",
    )
    state_b = create_study_planning_mentor_state(
        student_id="student_inter",
        student_context={"nickname": "Suresh", "education_level": "intermediate", "grade_or_year": 1, "group_stream": "MPC"},
        user_message="Study plan with advice for Intermediate MPC",
    )

    res_a = await graph.ainvoke(state_a)
    res_b = await graph.ainvoke(state_b)

    assert res_a["student_id"] == "student_10th"
    assert res_b["student_id"] == "student_inter"
    assert "10th Class Student A" in res_a["final_response"]
    assert "Inter MPC Student B" in res_b["final_response"]
