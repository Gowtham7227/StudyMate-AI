import pytest
from unittest.mock import AsyncMock, MagicMock
from backend.app.schemas.educational_content import (
    ContentBlock,
    StructuredEducationalContent,
    parse_markdown_to_blocks,
)
from backend.app.services.speech_cleaner import (
    clean_latex_math_for_speech,
    clean_text_for_speech,
)
from backend.app.agents.teacher import TeachingAgent
from backend.app.agents.quiz import QuizAgent, QuizQuestionSchema
from backend.app.agents.evaluation import EvaluationAgent, EvaluationResultSchema, _is_math_equivalent
from backend.app.services.llm_service import LLMResponse, TokenUsage
from backend.app.agents.state import AgentState

# ========================================================
# 1. LaTeX Math, Symbols, Fractions, Roots & Chemical Reactions
# ========================================================

def test_speech_cleaner_fractions_and_roots():
    """Verify fractions and square roots are translated into natural speech."""
    frac_speech = clean_latex_math_for_speech(r"\frac{a}{b}")
    assert "a divided by b" in frac_speech

    half_speech = clean_latex_math_for_speech(r"\frac{1}{2}")
    assert "half" in half_speech

    sqrt_speech = clean_latex_math_for_speech(r"\sqrt{x}")
    assert "square root of x" in sqrt_speech

    cube_root_speech = clean_latex_math_for_speech(r"\sqrt[3]{8}")
    assert "root 3 of 8" in cube_root_speech

def test_speech_cleaner_subscripts_and_superscripts():
    """Verify powers and index subscripts are converted for voice synthesis."""
    power_speech = clean_latex_math_for_speech(r"x^2 + y^3")
    assert "x squared" in power_speech
    assert "y cubed" in power_speech

    sub_speech = clean_latex_math_for_speech(r"v_0 + a_1")
    assert "v 0" in sub_speech
    assert "a 1" in sub_speech

def test_speech_cleaner_chemical_equations():
    """Verify chemical formulas and reaction arrows are translated cleanly."""
    chem_latex = r"2H_2 + O_2 \rightarrow 2H_2O"
    speech = clean_latex_math_for_speech(chem_latex)
    assert "yields" in speech
    assert "2H 2" in speech or "2 H 2" in speech or "H 2" in speech
    assert "plus" in speech

def test_speech_cleaner_known_physics_formulas():
    """Verify standard physics formulas are converted into natural spoken English."""
    assert "Force equals mass multiplied by acceleration" in clean_latex_math_for_speech(r"F = ma")
    assert "E equals m c squared" in clean_latex_math_for_speech(r"E = mc^2")
    assert "a squared plus b squared equals c squared" in clean_latex_math_for_speech(r"a^2 + b^2 = c^2")

# ========================================================
# 2. Full Text Markdown & TTS Speech Separation
# ========================================================

def test_clean_text_for_speech_strips_markdown_and_converts_math():
    """Verify Markdown headers, bolding, and LaTeX math are cleaned for voice TTS."""
    raw_markdown = (
        "### 📚 న్యూటన్ రెండవ నియమం (Newton's Second Law)\n\n"
        "ఒక వస్తువుపై పనిచేసే బలం ($F$) దాని ద్రవ్యరాశి ($m$) మరియు త్వరణం ($a$) ల లబ్దానికి సమానం:\n\n"
        "$$F = m \\cdot a$$\n\n"
        "- ఇక్కడ $F$ అంటే బలం (Newton లో).\n"
        "- $m$ అంటే ద్రవ్యరాశి (kg లో).\n"
    )

    spoken = clean_text_for_speech(raw_markdown)

    # Must NOT contain raw LaTeX backslashes or Markdown syntax
    assert "###" not in spoken
    assert "$$" not in spoken
    assert r"\cdot" not in spoken
    assert r"\(" not in spoken
    # Must preserve Telugu and English explanation
    assert "న్యూటన్" in spoken
    assert "Newton" in spoken
    assert "ద్రవ్యరాశి" in spoken
    assert "acceleration" in spoken or "mass" in spoken

def test_malformed_latex_handled_gracefully():
    """Verify malformed LaTeX does not throw exceptions and yields readable text."""
    malformed = r"\frac{incomplete"
    result = clean_latex_math_for_speech(malformed)
    assert isinstance(result, str)
    assert len(result) > 0

# ========================================================
# 3. Structured Content & Markdown Block Parsing
# ========================================================

def test_parse_markdown_to_blocks():
    """Verify parsing markdown with headers, equations, lists, and tables into ContentBlocks."""
    md = (
        "# గతిశక్తి (Kinetic Energy)\n\n"
        "కదిలే వస్తువుకు ఉండే శక్తిని గతిశక్తి అంటారు.\n\n"
        "$$\\text{KE} = \\frac{1}{2}mv^2$$\n\n"
        "- $m$: ద్రవ్యరాశి (kg)\n"
        "- $v$: వేగం (m/s)\n\n"
        "1. మొదటి దశ: సూత్రం రాయండి.\n"
        "2. రెండవ దశ: విలువలు ప్రతిక్షేపించండి.\n"
    )

    blocks = parse_markdown_to_blocks(md)
    types = [b.type for b in blocks]

    assert "heading" in types
    assert "paragraph" in types
    assert "equation" in types
    assert "bullet_list" in types
    assert "numbered_steps" in types

    eq_block = next(b for b in blocks if b.type == "equation")
    assert r"\frac{1}{2}mv^2" in eq_block.latex

def test_structured_content_to_markdown_preserves_latex():
    """Verify StructuredEducationalContent.to_markdown preserves LaTeX equations."""
    content = StructuredEducationalContent(
        title="Ohm's Law",
        learning_objective="Understand relationship between V, I, and R",
        blocks=[
            ContentBlock(type="paragraph", content="ఓమ్ నియమం ప్రకారం పొటెన్షియల్ తేడా విద్యుత్ ప్రవాహానికి అనులోమానుపాతంలో ఉంటుంది."),
            ContentBlock(type="equation", latex="V = I \\cdot R", label="Eq. 1"),
            ContentBlock(type="formula", latex="I = \\frac{V}{R}", variables={"V": "Voltage (V)", "I": "Current (A)", "R": "Resistance (\\Omega)"}),
        ],
    )

    md = content.to_markdown()
    assert "## Ohm's Law" in md
    assert "$$V = I \\cdot R$$" in md
    assert "$$I = \\frac{V}{R}$$" in md
    assert "$V$" in md

# ========================================================
# 4. Teaching Agent LaTeX Preservation & TTS Separation
# ========================================================

@pytest.mark.asyncio
async def test_teaching_agent_preserves_latex_and_separates_speech():
    """Verify TeachingAgent returns visual LaTeX formulas and separate speech text."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content=(
            "### 📚 కాంతి పరావర్తన సూత్రం (Law of Reflection)\n\n"
            "పతన కోణం ($i$) పరావర్తన కోణం ($r$) కి సమానంగా ఉంటుంది:\n\n"
            "$$\\angle i = \\angle r$$\n\n"
            "**ముఖ్యమైన ఉదాహరణ:** ఒక సమతల దర్పణంపై $30^\\circ$ కోణంలో కాంతి కిరణం పడితే, పరావర్తన కోణం కూడా $30^\\circ$ అవుతుంది."
        ),
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=40),
        latency_ms=100.0,
    ))

    agent = TeachingAgent(llm_service=mock_llm)
    state: AgentState = {
        "student_id": "std_10",
        "student_context": {
            "education_level": "school",
            "grade_or_year": 10,
            "group_stream": "",
            "preferred_language": "te-IN",
        },
        "active_topic_name": "Light Reflection",
        "verified_formulas_json": r"\angle i = \angle r",
        "user_message": "Explain reflection of light",
        "hop_count": 0,
        "llm_call_count": 0,
        "max_llm_budget": 1,
    }

    res_state = await agent.execute(state)

    # 1. Visual representation preserves exact LaTeX
    assert "$$\\angle i = \\angle r$$" in res_state["final_response"]
    assert res_state["visual_content"] is not None

    # 2. Structured blocks contain equation block
    blocks = res_state["structured_content"]["blocks"]
    assert any(b["type"] == "equation" for b in blocks)

    # 3. Speech text has no raw LaTeX symbols
    speech = res_state["speech_text"]
    assert speech is not None
    assert "$$" not in speech
    assert r"\angle" not in speech
    assert "angle" in speech.lower() or "i" in speech

# ========================================================
# 5. Quiz & Evaluation Agent Equation Compatibility
# ========================================================

@pytest.mark.asyncio
async def test_quiz_agent_equation_question_generation():
    """Verify QuizAgent produces questions with LaTeX and spoken speech separation."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content="",
        model="gemini-3.5-flash-lite",
        parsed_json=QuizQuestionSchema(
            question_text="If a force of $10\\text{ N}$ acts on a mass of $2\\text{ kg}$, calculate acceleration using $F = ma$.",
            expected_answer="5 m/s^2",
            speech_text="If a force of 10 Newtons acts on a mass of 2 kilograms, calculate acceleration using F equals m a.",
            hint="Divide force by mass.",
            difficulty="medium",
        ),
        usage=TokenUsage(total_tokens=25),
        latency_ms=80.0,
    ))

    agent = QuizAgent(llm_service=mock_llm)
    state: AgentState = {
        "student_id": "std_quiz_eq",
        "student_context": {"education_level": "school", "grade_or_year": 9, "preferred_language": "en-IN"},
        "active_topic_name": "Newton's Laws",
        "verified_formulas_json": "F = ma",
        "hop_count": 0,
        "llm_call_count": 0,
        "max_llm_budget": 1,
    }

    res_state = await agent.execute(state)
    q = res_state["quiz_question"]
    assert "$F = ma$" in q["question_text"]
    assert res_state["speech_text"] == "If a force of 10 Newtons acts on a mass of 2 kilograms, calculate acceleration using F equals m a."

@pytest.mark.asyncio
async def test_evaluation_agent_math_equivalence_and_solution():
    """Verify EvaluationAgent recognizes equivalent math expressions and provides step-by-step solution."""
    # Test internal equivalence checker
    assert _is_math_equivalent("1/2", "0.5") is True
    assert _is_math_equivalent("F = ma", "F=ma") is True
    assert _is_math_equivalent("5 m/s^2", "5m/s^2") is True

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content="",
        model="gemini-3.5-flash-lite",
        parsed_json=EvaluationResultSchema(
            is_correct=False,
            score=0.4,
            misconception="Multiplied force by mass instead of dividing.",
            step_by_step_solution="$$a = \\frac{F}{m} = \\frac{10\\text{ N}}{2\\text{ kg}} = 5\\text{ m/s}^2$$",
            feedback="Your formula is right, but remember acceleration is force divided by mass, not multiplied.",
            speech_text="Good effort, but acceleration is force divided by mass, which gives 5 meters per second squared.",
        ),
        usage=TokenUsage(total_tokens=30),
        latency_ms=90.0,
    ))

    agent = EvaluationAgent(llm_service=mock_llm)
    state: AgentState = {
        "student_id": "std_eval_eq",
        "quiz_question": {
            "question_text": "What is the acceleration when F = 10 N and m = 2 kg?",
            "expected_answer": "5 m/s^2",
        },
        "student_answer": "20 m/s^2",
        "hop_count": 0,
        "llm_call_count": 0,
        "max_llm_budget": 1,
    }

    res_state = await agent.execute(state)
    eval_res = res_state["evaluation_result"]
    assert eval_res["is_correct"] is False
    assert "$$a = \\frac{F}{m}" in res_state["final_response"]
    assert "meters per second squared" in res_state["speech_text"]

# ========================================================
# 6. Backward Compatibility with Existing Responses
# ========================================================

def test_backward_compatibility_plain_text():
    """Verify parse_markdown_to_blocks and speech cleaner handle raw plain text gracefully."""
    raw_text = "కాంతి సరళరేఖలో ప్రయాణిస్తుంది. దీనిని కాంతి ఋజుమార్గ ప్రయాణం అంటారు."
    blocks = parse_markdown_to_blocks(raw_text)
    assert len(blocks) == 1
    assert blocks[0].type == "paragraph"
    assert blocks[0].content == raw_text

    speech = clean_text_for_speech(raw_text)
    assert speech == raw_text


# ========================================================
# 7. Class-Level Adaptation & Telugu/Tanglish Explanation
# ========================================================

@pytest.mark.asyncio
async def test_class_level_adaptation_school_vs_intermediate():
    """Verify TeachingAgent adapts prompts according to student class level (Class 10 vs Inter MPC)."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content="కాన్సెప్ట్ వివరణ.",
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=20),
        latency_ms=50.0,
    ))
    agent = TeachingAgent(llm_service=mock_llm)

    # 1. School Class 10 student
    state_school: AgentState = {
        "student_id": "std_sch",
        "student_context": {"education_level": "school", "grade_or_year": 10, "group_stream": "", "preferred_language": "te-IN"},
        "active_topic_name": "Quadratic Equations",
        "verified_formulas_json": "ax^2 + bx + c = 0",
        "user_message": "How to find roots?",
        "hop_count": 0,
        "llm_call_count": 0,
        "max_llm_budget": 1,
    }
    await agent.execute(state_school)
    school_prompt = mock_llm.generate.call_args[1]["prompt"]
    assert "school grade 10" in school_prompt

    # 2. Intermediate 2nd Year MPC student
    state_inter: AgentState = {
        "student_id": "std_inter",
        "student_context": {"education_level": "intermediate", "grade_or_year": 2, "group_stream": "MPC", "preferred_language": "te-IN"},
        "active_topic_name": "Integration by Parts",
        "verified_formulas_json": r"\int u dv = uv - \int v du",
        "user_message": "Explain integration by parts formula",
        "hop_count": 0,
        "llm_call_count": 0,
        "max_llm_budget": 1,
    }
    await agent.execute(state_inter)
    inter_prompt = mock_llm.generate.call_args[1]["prompt"]
    assert "intermediate grade 2 student (MPC)" in inter_prompt

def test_step_by_step_math_solution_rendering():
    """Verify step-by-step mathematical calculations render into example blocks."""
    solution_md = (
        "### 📝 ఉదాహరణ: $2x + 6 = 12$\n\n"
        "**సమస్య (Problem):** $x$ విలువను కనుగొనండి.\n\n"
        "**సాధన దశలు (Step-by-Step Solution):**\n"
        "1. మొదటి దశ: ఇరువైపులా 6 తీసివేయండి: $2x = 12 - 6 = 6$\n"
        "2. రెండవ దశ: ఇరువైపులా 2 తో భాగించండి: $x = \\frac{6}{2} = 3$\n\n"
        "**తుది సమాధానం (Final Answer):** **$x = 3$**\n"
    )

    blocks = parse_markdown_to_blocks(solution_md)
    assert len(blocks) >= 2
    # Verify equations and steps were parsed cleanly
    steps_block = next((b for b in blocks if b.type == "numbered_steps"), None)
    assert steps_block is not None
    assert len(steps_block.items) == 2
    assert r"\frac{6}{2}" in steps_block.items[1]

# ========================================================
# 8. End-to-End Tutor Turn API Verification
# ========================================================

@pytest.mark.asyncio
async def test_tutor_api_turn_returns_structured_content_and_speech(client, db_session):
    """Verify POST /api/v1/tutor/turn returns structured_content, speech_text and response_text."""
    from backend.app.db.models.student import Student
    from backend.app.api.security import create_access_token

    student = Student(
        id="std_api_struct_test",
        nickname="Ravi",
        education_level="school",
        grade_or_year=10,
        preferred_language="te-IN",
        recovery_code_hash="argon2id$mock$hash",
    )
    db_session.add(student)
    await db_session.commit()

    token, _ = create_access_token(student.id)
    headers = {"Authorization": f"Bearer {token}"}

    payload = {
        "user_message": "న్యూటన్ రెండవ నియమం సూత్రం ఏమిటి?",
        "synthesize_speech": False,
    }

    res = await client.post("/api/v1/tutor/turn", json=payload, headers=headers)
    assert res.status_code == 200
    data = res.json()

    # 1. Backward-compatible primary response text
    assert "response_text" in data
    assert len(data["response_text"]) > 0

    # 2. Rich structured educational content
    assert "structured_content" in data
    assert data["structured_content"] is not None
    assert "blocks" in data["structured_content"]
    assert len(data["structured_content"]["blocks"]) > 0

    # 3. Clean speech text for TTS
    assert "speech_text" in data
    assert data["speech_text"] is not None
    assert len(data["speech_text"]) > 0
