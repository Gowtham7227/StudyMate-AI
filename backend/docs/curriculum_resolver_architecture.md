# Curriculum Intelligence Engine Architecture

## 1. Overview and Design Principles

The **Curriculum Intelligence Engine** provides deterministic, multilingual syllabus grounding for the AI Student Tutor. Rather than relying on non-deterministic Large Language Models (LLMs) or vector embeddings that risk hallucinating non-existent chapters or cross-contaminating grades, this engine resolves a student's natural-language learning query strictly against verified curriculum databases.

### Core Principles
1. **Zero LLM Resolution**: Topic resolution is 100% deterministic, explainable, and testable. No token cost, zero LLM latency, and zero hallucination risk.
2. **Multilingual by Design**: Supports English (`en-IN`), Telugu (`te-IN`), and Tanglish (`tanglish`) across all aliases and chapter titles.
3. **Strict Grade & Tier Scoping**: Enforces boundary isolation across School (Classes 1–10) and Intermediate (1st & 2nd Year MPC / BiPC).
4. **Normalized Cross-Stream Mapping**: Supports shared Intermediate chapters (Physics and Chemistry across TSBIE & BIEAP) without database duplication.
5. **Dual Provenance Attribution**: Maintains separate content source attribution (e.g., NCERT) and state translation/adaptation source attribution (e.g., SCERT Telangana).

---

## 2. Architecture & Resolution Pipeline

```mermaid
flowchart TD
    A["Raw Student Query & Context"] --> B["Multilingual Normalization"]
    B --> C["Extract Core Topic Phrase"]
    C --> D{"Generic Subject Query?"}

    D -- Yes --> E["Return Ambiguous + Candidate Chapters"]
    D -- No --> F["Fetch Scoped Topics (Grade, Stream, Tier)"]

    F --> G["Deterministic Scorer"]
    G --> H{"Match Found (Confidence >= 0.70)?"}

    H -- Yes --> I{"Tied Ambiguity (Score Diff < 0.08)?"}
    I -- Yes --> J["Return Ambiguous + Candidates"]
    I -- No --> K["Return Resolved Topic"]

    H -- No --> L{"Global Scan: Out-of-Scope Topic?"}
    L -- Yes --> M["Return Out of Scope + Actual Tier/Stream"]
    L -- No --> N["Return Not Found"]
```

---

## 3. Query Normalization & Tokenization Pipeline

### 3.1 NFKC Unicode & Punctuation Stripping
Incoming text is converted to NFKC standard form. Punctuation characters, brackets, quotes, hyphens, and whitespace variations are cleaned:
```python
cleaned = unicodedata.normalize("NFKC", text or "")
cleaned = re.sub(r"[\s\-_:,;!?\"'()\[\]{}\.\*\\\/#@$%^&=+<>]+", " ", cleaned.strip().lower())
```

### 3.2 Conversational Wrapper Stripping Order
To prevent English sub-strings from prematurely consuming compound phrases in other languages, regex stripping executes in strict order:
1. **Tanglish wrappers** (`explain cheyyi`, `gurinchi cheppandi`, `ante enti`, `nerpinchandi`)
2. **Telugu wrappers** (`(?:^|\s+)(నాకు|మాకు|నేను|దయచేసి)(?:\s+|$)`, `గురించి చెప్పండి`, `వివరణ ఇవ్వండి`, `పాఠ్యాంశం`)
3. **English wrappers** (`can you please explain`, `teach me about`, `i want to study`, `what is`, `test me on`)

### 3.3 Indic Boundary Protection
ASCII `\b` boundary assertions do not identify Indic/Telugu characters as word characters. The pipeline utilizes Unicode-aware whitespace patterns `(?:^|\s+)` and `(?:\s+|$)` to safely isolate Telugu particles without corrupting adjacent stems.

---

## 4. Deterministic Scoring Model

Candidate topics within the student's scope are evaluated against four descending tiers:

| Tier | Match Strategy | Base Confidence | Description |
|---|---|---|---|
| **Tier 1** | **Exact Alias Match** | `1.00` | Normalized core query or full query exactly equals a verified alias. |
| **Tier 2** | **Exact Title Match** | `0.98` | Normalized query matches English `chapter_title` or Telugu `chapter_title_telugu`. |
| **Tier 3** | **Phrase Containment** | `0.88 - 0.92` | Verified alias is contained within the query, or query is contained within alias (length >= 3 chars). |
| **Tier 4** | **Token Overlap** | `0.70 - 0.85` | Subset token overlap or Jaccard token overlap between query and alias tokens. |

### Ambiguity Threshold
If two or more distinct topics achieve a confidence score $\ge 0.75$ and the difference between their confidence scores is less than $0.08$, the query is classified as `status="ambiguous"` with `clarification_required=True`. The student is presented with candidate topics for explicit confirmation.

---

## 5. Cross-Stream Curriculum Mapping

### 5.1 The Intermediate Syllabus Reality
In Telangana (TSBIE) and Andhra Pradesh (BIEAP) state boards, the curriculum for:
- Intermediate 1st Year Physics & Chemistry
- Intermediate 2nd Year Physics & Chemistry
is **identical** across the **MPC** (Mathematics, Physics, Chemistry) and **BiPC** (Biology, Physics, Chemistry) streams.

### 5.2 Normalized Database Schema
Rather than creating duplicate topic records (which would cause alias collisions, fragmented student mastery, and duplicated quizzes), the system maintains a single canonical topic linked to the primary subject, with explicit cross-stream mappings:

```sql
CREATE TABLE topic_stream_mappings (
    id VARCHAR(36) PRIMARY KEY,
    topic_id VARCHAR(36) NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    target_stream VARCHAR(10) NOT NULL,
    target_subject_id VARCHAR(36) NOT NULL REFERENCES subjects(id) ON DELETE CASCADE,
    created_at TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    CONSTRAINT chk_stream_mapping_target CHECK (target_stream IN ('MPC', 'BiPC')),
    CONSTRAINT uq_topic_stream_mapping UNIQUE (topic_id, target_stream)
);
```

### 5.3 Resolver Scoping Logic
When an Intermediate BiPC student submits a query:
1. `_fetch_scoped_topics()` includes topics where `Subject.group_stream == "BiPC"` OR `TopicStreamMapping.target_stream == "BiPC"`.
2. BiPC students smoothly resolve `top_phy_inter1_motion`, `top_chem_inter1_atomic`, and `top_phy_inter2_charges`.
3. MPC-exclusive topics (such as `top_math_inter2_circle`) are excluded from scoped topics and flagged as `out_of_scope`.
4. BiPC-exclusive topics (such as `top_bot_inter1_living`) are excluded from MPC student scopes.

---

## 6. Dual Source Attribution Model

Each topic maintains dual provenance references:
1. **Primary Content Source (`source_id`)**: The national or authoritative syllabus document (e.g., NCERT / CBSE Rationalised Edition for School; Telangana & AP Board of Intermediate Education for Intermediate).
2. **Translation / Adaptation Source (`translation_source_id`)**: The regional textbook authority that localized or translated the syllabus into Telugu (e.g., SCERT Telangana School Textbooks; Telugu Akademi Hyderabad).

```mermaid
classDiagram
    class Topic {
        +String id
        +String chapter_title
        +String chapter_title_telugu
        +String source_id
        +String translation_source_id
    }
    class CurriculumSource {
        +String id
        +String board_or_state
        +String publication_source
        +String textbook_edition
    }
    Topic --> CurriculumSource : content_source (source_id)
    Topic --> CurriculumSource : translation_source (translation_source_id)
```

---

## 7. Resolution Result Contract (`TopicResolutionResult`)

```python
class TopicResolutionResult(BaseModel):
    status: str  # 'resolved', 'ambiguous', 'not_found', 'out_of_scope'
    topic_id: Optional[str] = None
    topic_title: Optional[str] = None
    chapter_title_telugu: Optional[str] = None
    subject_id: Optional[str] = None
    subject_name: Optional[str] = None
    education_level: Optional[str] = None
    grade_or_year: Optional[int] = None
    group_stream: Optional[str] = None
    matched_alias: Optional[str] = None
    matched_language: Optional[str] = None
    match_type: Optional[str] = None  # exact_alias, exact_title, phrase_containment, token_overlap
    confidence: float = 0.0
    candidate_topics: List[Dict[str, Any]] = []
    clarification_required: bool = False
    reason: str
```

### Response Status Definitions
- **`resolved`**: High confidence match ($\ge 0.70$) within student's enrolled grade/stream. Safe for immediate tutoring and quiz generation.
- **`ambiguous`**: Query matches multiple topics with tied scores OR query mentions only a subject name. `clarification_required=True` prompts the student with available chapters.
- **`out_of_scope`**: Query matches a legitimate syllabus topic that belongs to another grade or stream. The tutor politely explains which grade/stream owns the topic.
- **`not_found`**: Query does not correspond to any verified syllabus topic in the curriculum.
