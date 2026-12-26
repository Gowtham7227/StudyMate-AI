"""
Phase P — Multi-Board Versioned Curriculum Intelligence Service.

Provides:
1. Extensible Board Registry:
   - Andhra Pradesh SSC / SCERT (`ap_ssc`, Classes 1–10, Telugu & English/Bilingual)
   - CBSE (`cbse`, Classes 1–12, Science/Commerce/Humanities + electives)
   - CISCE (`cisce`, Pre-school–Class 8 CISCE Curriculum, Classes 9–10 ICSE, Classes 11–12 ISC)
   - Andhra Pradesh Intermediate BIEAP (`ap_intermediate`, 1st & 2nd Year MPC & BiPC + languages)
   - Designed declaratively so Telangana Intermediate (`ts_bie`) & other state boards plug in directly.
2. Official-source-first Document & Entry Versioning:
   - Tracks official portal URLs, academic year sessions, current vs superseded vs awaiting_verification.
   - Explicitly separates verified DB-backed entries (`verified_official`) from un-ingested PDF
     documents (`pending_verification`); never fabricates chapter lists, marks, or blueprints.
3. Student-Scoped Curriculum Selection & Non-Destructive Switching:
   - Strict `student_id` isolation, confirmation-gated switching, preserving historical mastery/progress.
4. Board-Aware Multilingual Topic Resolution & Conditional Prompt Context (0 LLM calls).
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import and_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic
from backend.app.db.models.curriculum_registry import (
    CurriculumDocument,
    CurriculumEntry,
    StudentCurriculumProfile,
)
from backend.app.db.models.student import Student
from backend.app.db.session import get_session_dialect_name
from backend.app.services.curriculum_resolver import (
    CurriculumTopicResolver,
    extract_core_topic_phrase,
    normalize_query_text,
)

CURRENT_ACADEMIC_YEAR = "2026-2027"
PRIOR_ACADEMIC_YEAR = "2024-2025"

OFFICIAL_PORTALS: Dict[str, str] = {
    "ap_ssc": "https://cse.ap.gov.in/textBooksDownloadingPageTEBilingual",
    "ts_ssc": "https://scert.telangana.gov.in/",
    "cbse": "https://cbseacademic.nic.in/curriculum_2027.html",
    "cisce": "https://cisce.ac/publications/",
    "ap_intermediate": "https://bieap.apcfss.in/",
    "ts_intermediate": "https://tgbie.cgg.gov.in/",
}

BOARD_REGISTRY: Dict[str, Dict[str, Any]] = {
    "ap_ssc": {
        "board_code": "ap_ssc",
        "board_name": "Andhra Pradesh SSC / SCERT",
        "jurisdiction": "Andhra Pradesh",
        "education_level": "school",
        "classes": list(range(1, 11)),  # Classes 1..10
        "mediums": ["te-IN", "en-IN", "bilingual"],
        "streams_by_grade": {},
        "official_url": OFFICIAL_PORTALS["ap_ssc"],
        "default_academic_year": CURRENT_ACADEMIC_YEAR,
        "academic_years": [CURRENT_ACADEMIC_YEAR, "2025-2026", PRIOR_ACADEMIC_YEAR],
        "subjects_by_band": {
            "ap_ssc_primary": {
                "grades": [1, 2, 3, 4, 5],
                "label": "AP SCERT Primary (Classes 1-5)",
                "subjects": ["Telugu", "English", "Mathematics", "Environmental Studies (EVS)"],
            },
            "ap_ssc_upper_primary": {
                "grades": [6, 7, 8],
                "label": "AP SCERT Upper Primary (Classes 6-8)",
                "subjects": ["Telugu", "English", "Hindi", "Mathematics", "General Science", "Social Studies"],
            },
            "ap_ssc_secondary": {
                "grades": [9, 10],
                "label": "AP SSC Secondary (Classes 9-10)",
                "subjects": [
                    "Telugu",
                    "English",
                    "Hindi",
                    "Mathematics",
                    "Physical Science",
                    "Biological Science",
                    "Social Studies",
                ],
            },
        },
    },
    "cbse": {
        "board_code": "cbse",
        "board_name": "CBSE (NCERT / Central Board)",
        "jurisdiction": "National (India)",
        "education_level": "school",
        "classes": list(range(1, 13)),  # Classes 1..12
        "mediums": ["en-IN", "hi-IN", "bilingual"],
        "streams_by_grade": {
            11: ["Science", "Commerce", "Humanities"],
            12: ["Science", "Commerce", "Humanities"],
        },
        "official_url": OFFICIAL_PORTALS["cbse"],
        "default_academic_year": CURRENT_ACADEMIC_YEAR,
        "academic_years": [CURRENT_ACADEMIC_YEAR, "2025-2026", PRIOR_ACADEMIC_YEAR],
        "subjects_by_band": {
            "cbse_primary": {
                "grades": [1, 2, 3, 4, 5],
                "label": "CBSE Foundational & Preparatory (Classes 1-5)",
                "subjects": ["English", "Hindi", "Mathematics", "Environmental Studies (EVS)"],
            },
            "cbse_middle": {
                "grades": [6, 7, 8],
                "label": "CBSE Middle Stage (Classes 6-8)",
                "subjects": ["English", "Hindi", "Sanskrit", "Mathematics", "Science", "Social Science"],
            },
            "cbse_secondary": {
                "grades": [9, 10],
                "label": "CBSE Secondary (Classes 9-10)",
                "subjects": [
                    "English",
                    "Hindi",
                    "Mathematics",
                    "Science",
                    "Social Science",
                    "Artificial Intelligence / Computer Applications",
                ],
            },
            "cbse_senior_secondary_Science": {
                "grades": [11, 12],
                "stream": "Science",
                "label": "CBSE Senior Secondary — Science",
                "subjects": ["English Core", "Physics", "Chemistry", "Mathematics", "Biology", "Computer Science"],
            },
            "cbse_senior_secondary_Commerce": {
                "grades": [11, 12],
                "stream": "Commerce",
                "label": "CBSE Senior Secondary — Commerce",
                "subjects": ["English Core", "Accountancy", "Business Studies", "Economics", "Mathematics"],
            },
            "cbse_senior_secondary_Humanities": {
                "grades": [11, 12],
                "stream": "Humanities",
                "label": "CBSE Senior Secondary — Humanities",
                "subjects": ["English Core", "History", "Political Science", "Geography", "Economics", "Psychology"],
            },
        },
    },
    "cisce": {
        "board_code": "cisce",
        "board_name": "CISCE (CISCE / ICSE / ISC)",
        "jurisdiction": "National (India)",
        "education_level": "school",
        "classes": list(range(0, 13)),  # 0 = Pre-school, 1..8 CISCE, 9..10 ICSE, 11..12 ISC
        "mediums": ["en-IN"],
        "streams_by_grade": {
            11: ["Science", "Commerce", "Humanities"],
            12: ["Science", "Commerce", "Humanities"],
        },
        "official_url": OFFICIAL_PORTALS["cisce"],
        "default_academic_year": CURRENT_ACADEMIC_YEAR,
        "academic_years": [CURRENT_ACADEMIC_YEAR, "2025-2026", PRIOR_ACADEMIC_YEAR],
        "subjects_by_band": {
            "cisce_preschool_8": {
                "grades": [0, 1, 2, 3, 4, 5, 6, 7, 8],
                "label": "CISCE Curriculum (Pre-school–Class 8)",
                "subjects": [
                    "English",
                    "Second Language",
                    "Mathematics",
                    "Environmental Studies / Science",
                    "Physics",
                    "Chemistry",
                    "Biology",
                    "History & Civics",
                    "Geography",
                    "Computer Studies",
                ],
            },
            "icse": {
                "grades": [9, 10],
                "label": "ICSE Examination Pathway (Classes 9-10)",
                "subjects": [
                    "English",
                    "Second Language",
                    "History, Civics & Geography",
                    "Mathematics",
                    "Physics",
                    "Chemistry",
                    "Biology",
                    "Computer Applications",
                    "Commercial Studies",
                    "Economics",
                ],
            },
            "isc_Science": {
                "grades": [11, 12],
                "stream": "Science",
                "label": "ISC Examination Pathway — Science (Classes 11-12)",
                "subjects": ["English", "Physics", "Chemistry", "Mathematics", "Biology", "Computer Science"],
            },
            "isc_Commerce": {
                "grades": [11, 12],
                "stream": "Commerce",
                "label": "ISC Examination Pathway — Commerce (Classes 11-12)",
                "subjects": ["English", "Accounts", "Commerce", "Economics", "Mathematics"],
            },
            "isc_Humanities": {
                "grades": [11, 12],
                "stream": "Humanities",
                "label": "ISC Examination Pathway — Humanities (Classes 11-12)",
                "subjects": ["English", "History", "Political Science", "Geography", "Psychology", "Economics"],
            },
        },
    },
    "ap_intermediate": {
        "board_code": "ap_intermediate",
        "board_name": "Andhra Pradesh Board of Intermediate Education (BIEAP)",
        "jurisdiction": "Andhra Pradesh",
        "education_level": "intermediate",
        "classes": [1, 2],  # 1 = First Year, 2 = Second Year
        "mediums": ["en-IN", "te-IN", "bilingual"],
        "streams_by_grade": {
            1: ["MPC", "BiPC"],
            2: ["MPC", "BiPC"],
        },
        "official_url": OFFICIAL_PORTALS["ap_intermediate"],
        "default_academic_year": CURRENT_ACADEMIC_YEAR,
        "academic_years": [CURRENT_ACADEMIC_YEAR, "2025-2026", PRIOR_ACADEMIC_YEAR],
        "subjects_by_band": {
            "ap_inter_year1_MPC": {
                "grades": [1],
                "stream": "MPC",
                "label": "AP Intermediate First Year — MPC",
                "subjects": ["Mathematics (Year 1)", "Physics (Year 1)", "Chemistry (Year 1)", "English", "Second Language (Telugu/Sanskrit/Hindi)"],
            },
            "ap_inter_year1_BiPC": {
                "grades": [1],
                "stream": "BiPC",
                "label": "AP Intermediate First Year — BiPC",
                "subjects": ["Botany (Year 1)", "Zoology (Year 1)", "Physics (Year 1)", "Chemistry (Year 1)", "English", "Second Language (Telugu/Sanskrit/Hindi)"],
            },
            "ap_inter_year2_MPC": {
                "grades": [2],
                "stream": "MPC",
                "label": "AP Intermediate Second Year — MPC",
                "subjects": ["Mathematics (Year 2)", "Physics (Year 2)", "Chemistry (Year 2)", "English", "Second Language (Telugu/Sanskrit/Hindi)"],
            },
            "ap_inter_year2_BiPC": {
                "grades": [2],
                "stream": "BiPC",
                "label": "AP Intermediate Second Year — BiPC",
                "subjects": ["Botany (Year 2)", "Zoology (Year 2)", "Physics (Year 2)", "Chemistry (Year 2)", "English", "Second Language (Telugu/Sanskrit/Hindi)"],
            },
        },
    },
    "ts_ssc": {
        "board_code": "ts_ssc",
        "board_name": "Telangana SSC / SCERT",
        "jurisdiction": "Telangana",
        "education_level": "school",
        "classes": list(range(1, 11)),  # Classes 1..10
        "mediums": ["te-IN", "en-IN", "bilingual"],
        "streams_by_grade": {},
        "official_url": OFFICIAL_PORTALS["ts_ssc"],
        "default_academic_year": CURRENT_ACADEMIC_YEAR,
        "academic_years": [CURRENT_ACADEMIC_YEAR, "2025-2026", PRIOR_ACADEMIC_YEAR],
        "subjects_by_band": {
            "ts_ssc_foundational": {
                "grades": [1, 2],
                "label": "TS SCERT Foundational Primary (Classes 1-2)",
                "subjects": ["Telugu", "English", "Mathematics"],
            },
            "ts_ssc_preparatory": {
                "grades": [3, 4, 5],
                "label": "TS SCERT Primary (Classes 3-5)",
                "subjects": ["Telugu", "English", "Mathematics", "Environmental Studies (EVS)"],
            },
            "ts_ssc_upper_primary": {
                "grades": [6, 7, 8],
                "label": "TS SCERT Upper Primary (Classes 6-8)",
                "subjects": ["Telugu", "English", "Hindi", "Mathematics", "General Science", "Social Studies"],
            },
            "ts_ssc_secondary": {
                "grades": [9, 10],
                "label": "Telangana SSC Secondary (Classes 9-10)",
                "subjects": [
                    "Telugu",
                    "English",
                    "Hindi",
                    "Mathematics",
                    "Physical Science",
                    "Biological Science",
                    "Social Studies",
                ],
            },
        },
    },
    "ts_intermediate": {
        "board_code": "ts_intermediate",
        "board_name": "Telangana Board of Intermediate Education (TGBIE)",
        "jurisdiction": "Telangana",
        "education_level": "intermediate",
        "future_scope": True,
        "classes": [1, 2],  # 1 = First Year, 2 = Second Year
        "mediums": ["en-IN", "te-IN", "bilingual"],
        "streams_by_grade": {
            1: ["MPC", "BiPC"],
            2: ["MPC", "BiPC"],
        },
        "official_url": OFFICIAL_PORTALS["ts_intermediate"],
        "default_academic_year": CURRENT_ACADEMIC_YEAR,
        "academic_years": [CURRENT_ACADEMIC_YEAR, "2025-2026", PRIOR_ACADEMIC_YEAR],
        "subjects_by_band": {
            "ts_inter_year1_MPC": {
                "grades": [1],
                "stream": "MPC",
                "label": "TS Intermediate First Year — MPC (Future Scope)",
                "subjects": ["Mathematics (Year 1)", "Physics (Year 1)", "Chemistry (Year 1)", "English", "Second Language (Telugu/Sanskrit/Hindi)"],
            },
            "ts_inter_year1_BiPC": {
                "grades": [1],
                "stream": "BiPC",
                "label": "TS Intermediate First Year — BiPC (Future Scope)",
                "subjects": ["Botany (Year 1)", "Zoology (Year 1)", "Physics (Year 1)", "Chemistry (Year 1)", "English", "Second Language (Telugu/Sanskrit/Hindi)"],
            },
            "ts_inter_year2_MPC": {
                "grades": [2],
                "stream": "MPC",
                "label": "TS Intermediate Second Year — MPC (Future Scope)",
                "subjects": ["Mathematics (Year 2)", "Physics (Year 2)", "Chemistry (Year 2)", "English", "Second Language (Telugu/Sanskrit/Hindi)"],
            },
            "ts_inter_year2_BiPC": {
                "grades": [2],
                "stream": "BiPC",
                "label": "TS Intermediate Second Year — BiPC (Future Scope)",
                "subjects": ["Botany (Year 2)", "Zoology (Year 2)", "Physics (Year 2)", "Chemistry (Year 2)", "English", "Second Language (Telugu/Sanskrit/Hindi)"],
            },
        },
    },
}

# Pre-seed board-specific curriculum documents & verified entries linking existing
# CurriculumSource / Topic items while explicitly tagging un-fetched chapters as `pending_verification`.
_PHASE_P_OFFICIAL_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "id": "cdoc_ap_ssc_current",
        "board_code": "ap_ssc",
        "board_name": "Andhra Pradesh SSC / SCERT",
        "jurisdiction": "Andhra Pradesh",
        "pathway": "ap_ssc_secondary",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "class_or_year_label": "Classes 1-10",
        "grade_num": 10,
        "stream_code": None,
        "subject_name": "Mathematics & Sciences (Bilingual)",
        "medium": "bilingual",
        "document_title": "AP School Education / SCERT TE Bilingual Textbooks Portal (Classes 1-10)",
        "official_url": OFFICIAL_PORTALS["ap_ssc"],
        "publication_date": "2026-04-01",
        "verification_status": "verified_official",
        "lifecycle_status": "current",
        "version": 2,
        "legacy_source_id": "src_scert_ap_2026",
    },
    {
        "id": "cdoc_ap_ssc_superseded_2024",
        "board_code": "ap_ssc",
        "board_name": "Andhra Pradesh SSC / SCERT",
        "jurisdiction": "Andhra Pradesh",
        "pathway": "ap_ssc_secondary",
        "academic_year": PRIOR_ACADEMIC_YEAR,
        "class_or_year_label": "Classes 1-10",
        "grade_num": 10,
        "stream_code": None,
        "subject_name": "AP SCERT Archive (2024-2025)",
        "medium": "bilingual",
        "document_title": "AP SCERT 2024-2025 Syllabus Reference",
        "official_url": OFFICIAL_PORTALS["ap_ssc"],
        "publication_date": "2024-06-01",
        "verification_status": "verified_official",
        "lifecycle_status": "superseded",
        "version": 1,
        "legacy_source_id": "src_scert_ap_2026",
    },
    {
        "id": "cdoc_cbse_current",
        "board_code": "cbse",
        "board_name": "CBSE",
        "jurisdiction": "National (India)",
        "pathway": "cbse_secondary",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "class_or_year_label": "Classes 1-12",
        "grade_num": 10,
        "stream_code": None,
        "subject_name": "CBSE Academic Curriculum 2026-27 (Secondary & Core Sciences)",
        "medium": "en-IN",
        "document_title": "CBSE Academic Curriculum 2026-27 (NEP 2020 / NCF-SE 2023)",
        "official_url": OFFICIAL_PORTALS["cbse"],
        "publication_date": "2026-03-30",
        "verification_status": "verified_official",
        "lifecycle_status": "current",
        "version": 2,
        "legacy_source_id": "src_ncert_school_2024",
    },
    {
        "id": "cdoc_cbse_sr_electives_pending",
        "board_code": "cbse",
        "board_name": "CBSE",
        "jurisdiction": "National (India)",
        "pathway": "cbse_senior_secondary",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "class_or_year_label": "Classes 11-12",
        "grade_num": 12,
        "stream_code": "Commerce",
        "subject_name": "CBSE Senior Secondary Electives & Detailed Subject PDFs",
        "medium": "en-IN",
        "document_title": "CBSE 2026-27 Senior Secondary Subject-Wise Syllabus PDFs (Awaiting Full PDF Extraction)",
        "official_url": OFFICIAL_PORTALS["cbse"],
        "publication_date": "2026-03-30",
        "verification_status": "pending_verification",
        "lifecycle_status": "awaiting_verification",
        "version": 1,
        "legacy_source_id": None,
    },
    {
        "id": "cdoc_cisce_preschool8_pending",
        "board_code": "cisce",
        "board_name": "CISCE",
        "jurisdiction": "National (India)",
        "pathway": "cisce_preschool_8",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "class_or_year_label": "Pre-school to Class 8",
        "grade_num": 8,
        "stream_code": None,
        "subject_name": "CISCE Pre-school to Class 8 Curriculum Publications",
        "medium": "en-IN",
        "document_title": "CISCE Publications Curriculum Framework (Pre-school to Class 8)",
        "official_url": OFFICIAL_PORTALS["cisce"],
        "publication_date": None,
        "verification_status": "pending_verification",
        "lifecycle_status": "awaiting_verification",
        "version": 1,
        "legacy_source_id": None,
    },
    {
        "id": "cdoc_cisce_icse_9_10",
        "board_code": "cisce",
        "board_name": "CISCE",
        "jurisdiction": "National (India)",
        "pathway": "icse",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "class_or_year_label": "Classes 9-10 (ICSE)",
        "grade_num": 9,
        "stream_code": None,
        "subject_name": "ICSE Physics, Chemistry, Biology & Mathematics",
        "medium": "en-IN",
        "document_title": "CISCE ICSE Regulations & Syllabuses Index (Classes 9-10)",
        "official_url": OFFICIAL_PORTALS["cisce"],
        "publication_date": None,
        "verification_status": "verified_official",
        "lifecycle_status": "current",
        "version": 1,
        "legacy_source_id": None,
    },
    {
        "id": "cdoc_cisce_isc_11_12_pending",
        "board_code": "cisce",
        "board_name": "CISCE",
        "jurisdiction": "National (India)",
        "pathway": "isc",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "class_or_year_label": "Classes 11-12 (ISC)",
        "grade_num": 12,
        "stream_code": "Science",
        "subject_name": "ISC Syllabuses & Electives (Classes 11-12)",
        "medium": "en-IN",
        "document_title": "CISCE ISC Regulations & Syllabuses Index (Classes 11-12)",
        "official_url": OFFICIAL_PORTALS["cisce"],
        "publication_date": None,
        "verification_status": "pending_verification",
        "lifecycle_status": "awaiting_verification",
        "version": 1,
        "legacy_source_id": None,
    },
    {
        "id": "cdoc_ap_inter_y1_current",
        "board_code": "ap_intermediate",
        "board_name": "AP Board of Intermediate Education (BIEAP)",
        "jurisdiction": "Andhra Pradesh",
        "pathway": "ap_inter_year1",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "class_or_year_label": "First Year",
        "grade_num": 1,
        "stream_code": "MPC",
        "subject_name": "BIEAP First Year MPC & BiPC + Languages",
        "medium": "bilingual",
        "document_title": "BIEAP Intermediate First Year Syllabus Portal (MPC / BiPC)",
        "official_url": OFFICIAL_PORTALS["ap_intermediate"],
        "publication_date": None,
        "verification_status": "verified_official",
        "lifecycle_status": "current",
        "version": 1,
        "legacy_source_id": "src_bieap_inter_2026",
    },
    {
        "id": "cdoc_ap_inter_y2_current",
        "board_code": "ap_intermediate",
        "board_name": "AP Board of Intermediate Education (BIEAP)",
        "jurisdiction": "Andhra Pradesh",
        "pathway": "ap_inter_year2",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "class_or_year_label": "Second Year",
        "grade_num": 2,
        "stream_code": "BiPC",
        "subject_name": "BIEAP Second Year MPC & BiPC + Languages",
        "medium": "bilingual",
        "document_title": "BIEAP Intermediate Second Year Syllabus Portal (MPC / BiPC)",
        "official_url": OFFICIAL_PORTALS["ap_intermediate"],
        "publication_date": None,
        "verification_status": "verified_official",
        "lifecycle_status": "current",
        "version": 1,
        "legacy_source_id": "src_bieap_inter_2026",
    },
    {
        "id": "cdoc_ts_ssc_pending_2026",
        "board_code": "ts_ssc",
        "board_name": "Telangana SSC / SCERT",
        "jurisdiction": "Telangana",
        "pathway": "ts_ssc_secondary",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "class_or_year_label": "Classes 1-10",
        "grade_num": 10,
        "stream_code": None,
        "subject_name": "Telangana SCERT School Subjects (Classes 1-10 — Pending Official PDF Ingestion)",
        "medium": "bilingual",
        "document_title": "SCERT Telangana Official Portal Index (Classes 1-10 — Awaiting Official Verification)",
        "official_url": OFFICIAL_PORTALS["ts_ssc"],
        "publication_date": None,
        "verification_status": "pending_verification",
        "lifecycle_status": "awaiting_verification",
        "version": 1,
        "legacy_source_id": "src_scert_telangana_2026",
    },
    {
        "id": "cdoc_ts_inter_future_pending",
        "board_code": "ts_intermediate",
        "board_name": "Telangana Board of Intermediate Education (TGBIE)",
        "jurisdiction": "Telangana",
        "pathway": "ts_inter_year1",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "class_or_year_label": "First & Second Year",
        "grade_num": 1,
        "stream_code": "MPC",
        "subject_name": "TGBIE Intermediate MPC & BiPC (Future Scope — Pending Official PDF Ingestion)",
        "medium": "bilingual",
        "document_title": "TGBIE Official Portal Reference (Future Scope — Awaiting Official Verification)",
        "official_url": OFFICIAL_PORTALS["ts_intermediate"],
        "publication_date": None,
        "verification_status": "pending_verification",
        "lifecycle_status": "awaiting_verification",
        "version": 1,
        "legacy_source_id": "src_tgbie_inter_2026",
    },
]

# Explicit board-differentiated normalized chapter entries
_PHASE_P_ENTRIES: List[Dict[str, Any]] = [
    # AP SSC Class 10 Mathematics -> Quadratic Equations (distinct from CBSE & ICSE)
    {
        "id": "cent_apssc_10_quad",
        "document_id": "cdoc_ap_ssc_current",
        "board_code": "ap_ssc",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "grade_num": 10,
        "pathway": "ap_ssc_secondary",
        "stream_code": None,
        "subject_name": "Mathematics",
        "subject_aliases_json": json.dumps(["maths", "ganitham", "గణితం"]),
        "medium": "bilingual",
        "unit_name": "Algebra",
        "chapter_number": 5,
        "chapter_title": "Quadratic Equations (AP SSC)",
        "chapter_title_telugu": "వర్గ సమీకరణాలు (AP SSC)",
        "topic_title": "Quadratic Equations",
        "topic_aliases_json": json.dumps(["quadratic equations", "quadratic formula", "వర్గ సమీకరణాలు", "varga sameekaranalu"]),
        "learning_outcomes_json": json.dumps([
            "Express quadratic equations in standard form ax^2 + bx + c = 0 (a != 0)",
            "Solve quadratic equations via factorization, completing the square, and quadratic formula",
            "Analyze nature of roots using discriminant D = b^2 - 4ac",
        ]),
        "verified_formulas_json": json.dumps(["ax^2 + bx + c = 0", "x = (-b ± √(b^2 - 4ac)) / (2a)", "D = b^2 - 4ac"]),
        "verification_status": "verified_official",
        "legacy_topic_id": "top_math_10_quad",
    },
    # CBSE Class 10 Mathematics -> Quadratic Equations
    {
        "id": "cent_cbse_10_quad",
        "document_id": "cdoc_cbse_current",
        "board_code": "cbse",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "grade_num": 10,
        "pathway": "cbse_secondary",
        "stream_code": None,
        "subject_name": "Mathematics",
        "subject_aliases_json": json.dumps(["maths", "mathematics"]),
        "medium": "en-IN",
        "unit_name": "Unit II: Algebra",
        "chapter_number": 4,
        "chapter_title": "Quadratic Equations (CBSE NCERT)",
        "chapter_title_telugu": None,
        "topic_title": "Quadratic Equations",
        "topic_aliases_json": json.dumps(["quadratic equations", "quadratic formula", "discriminant"]),
        "learning_outcomes_json": json.dumps([
            "Standard form ax^2 + bx + c = 0 (a != 0) per CBSE rationalised NCERT",
            "Solutions by factorisation and quadratic formula",
            "Relationship between discriminant b^2 - 4ac and nature of roots",
        ]),
        "verified_formulas_json": json.dumps(["ax^2 + bx + c = 0", "x = (-b ± √(b^2 - 4ac)) / (2a)", "D = b^2 - 4ac"]),
        "verification_status": "verified_official",
        "legacy_topic_id": "top_math_10_quad",
    },
    # CBSE Class 8 Science -> Cell & Crop/Plant Foundation + Class 7/8 Photosynthesis entry
    {
        "id": "cent_cbse_8_cell",
        "document_id": "cdoc_cbse_current",
        "board_code": "cbse",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "grade_num": 8,
        "pathway": "cbse_middle",
        "stream_code": None,
        "subject_name": "Science",
        "subject_aliases_json": json.dumps(["science", "general science"]),
        "medium": "en-IN",
        "unit_name": "The World of the Living",
        "chapter_number": 8,
        "chapter_title": "Cell – Structure and Functions",
        "chapter_title_telugu": "కణం – నిర్మాణం మరియు విధులు",
        "topic_title": "Cell – Structure and Functions",
        "topic_aliases_json": json.dumps(["cell", "cell structure", "plant cell", "animal cell"]),
        "learning_outcomes_json": json.dumps([
            "Identify cell as basic structural and functional unit of organisms",
            "Compare plant and animal cells at CBSE Class 8 level",
        ]),
        "verified_formulas_json": None,
        "verification_status": "verified_official",
        "legacy_topic_id": "top_sci_8_cell",
    },
    {
        "id": "cent_cbse_8_photosynthesis",
        "document_id": "cdoc_cbse_current",
        "board_code": "cbse",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "grade_num": 8,
        "pathway": "cbse_middle",
        "stream_code": None,
        "subject_name": "Science",
        "subject_aliases_json": json.dumps(["science", "biology", "plant nutrition"]),
        "medium": "en-IN",
        "unit_name": "Food & Nutrition Foundation",
        "chapter_number": 1,
        "chapter_title": "Nutrition in Plants & Photosynthesis (CBSE)",
        "chapter_title_telugu": "కిరణజన్య సంయోగక్రియ",
        "topic_title": "Photosynthesis",
        "topic_aliases_json": json.dumps(["photosynthesis", "autotrophic nutrition", "కిరణజన్య సంయోగక్రియ", "chlorophyll"]),
        "learning_outcomes_json": json.dumps([
            "Explain how chlorophyll captures solar energy to synthesize carbohydrates from CO2 and water",
            "Verify word/balanced equation 6CO2 + 6H2O -> C6H12O6 + 6O2",
        ]),
        "verified_formulas_json": json.dumps(["6CO_2 + 6H_2O -> C_6H_{12}O_6 + 6O_2"]),
        "verification_status": "verified_official",
        "legacy_topic_id": None,
    },
    # AP SSC Class 10 Biological Science -> Nutrition & Photosynthesis
    {
        "id": "cent_apssc_10_photosynthesis",
        "document_id": "cdoc_ap_ssc_current",
        "board_code": "ap_ssc",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "grade_num": 10,
        "pathway": "ap_ssc_secondary",
        "stream_code": None,
        "subject_name": "Biological Science",
        "subject_aliases_json": json.dumps(["biology", "biological science", "science", "జీవశాస్త్రం"]),
        "medium": "bilingual",
        "unit_name": "Life Processes",
        "chapter_number": 1,
        "chapter_title": "Nutrition – Food Supplying System (Photosynthesis)",
        "chapter_title_telugu": "పోషణ – ఆహార సరఫరా వ్యవస్థ (కిరణజన్య సంయోగక్రియ)",
        "topic_title": "Photosynthesis",
        "topic_aliases_json": json.dumps(["photosynthesis", "nutrition", "కిరణజన్య సంయోగక్రియ", "poshana"]),
        "learning_outcomes_json": json.dumps([
            "Describe light and dark reactions of photosynthesis at AP SSC Class 10 Biological Science level",
            "State the balanced chemical equation 6CO2 + 12H2O -> C6H12O6 + 6H2O + 6O2",
        ]),
        "verified_formulas_json": json.dumps(["6CO_2 + 12H_2O -> C_6H_{12}O_6 + 6H_2O + 6O_2"]),
        "verification_status": "verified_official",
        "legacy_topic_id": None,
    },
    # ICSE Class 9 Physics (explicitly ICSE pathway, NOT CISCE 1-8 and NOT ISC 11-12)
    {
        "id": "cent_cisce_icse_9_physics_motion",
        "document_id": "cdoc_cisce_icse_9_10",
        "board_code": "cisce",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "grade_num": 9,
        "pathway": "icse",
        "stream_code": None,
        "subject_name": "Physics",
        "subject_aliases_json": json.dumps(["physics", "science paper 1", "భౌతిక శాస్త్రం"]),
        "medium": "en-IN",
        "unit_name": "Motion in One Dimension & Laws of Motion",
        "chapter_number": 2,
        "chapter_title": "Motion in One Dimension & Newton's Laws (ICSE Class 9)",
        "chapter_title_telugu": None,
        "topic_title": "Motion in One Dimension & Newton's Laws",
        "topic_aliases_json": json.dumps(["physics", "motion in one dimension", "equations of motion", "newton laws", "icse physics"]),
        "learning_outcomes_json": json.dumps([
            "Distinguish distance vs displacement and speed vs velocity (ICSE Class 9)",
            "Apply equations of uniformly accelerated motion v = u + at, s = ut + 1/2 at^2",
        ]),
        "verified_formulas_json": json.dumps(["v = u + at", "s = ut + \\frac{1}{2}at^2", "F = ma"]),
        "verification_status": "verified_official",
        "legacy_topic_id": None,
    },
    # CISCE Class 7 (Pre-school to Class 8 pathway — never ICSE!)
    {
        "id": "cent_cisce_7_math_pending",
        "document_id": "cdoc_cisce_preschool8_pending",
        "board_code": "cisce",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "grade_num": 7,
        "pathway": "cisce_preschool_8",
        "stream_code": None,
        "subject_name": "Mathematics",
        "subject_aliases_json": json.dumps(["mathematics", "maths"]),
        "medium": "en-IN",
        "unit_name": "Number System & Algebra (Awaiting Official PDF Extraction)",
        "chapter_number": 1,
        "chapter_title": "CISCE Class 7 Mathematics Framework",
        "chapter_title_telugu": None,
        "topic_title": "CISCE Class 7 Mathematics",
        "topic_aliases_json": json.dumps(["cisce class 7 mathematics", "integers", "fractions"]),
        "learning_outcomes_json": "[]",
        "verified_formulas_json": None,
        "verification_status": "pending_verification",
        "legacy_topic_id": None,
    },
    # AP Intermediate First Year MPC Mathematics
    {
        "id": "cent_apinter_y1_mpc_math",
        "document_id": "cdoc_ap_inter_y1_current",
        "board_code": "ap_intermediate",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "grade_num": 1,
        "pathway": "ap_inter_year1",
        "stream_code": "MPC",
        "subject_name": "Mathematics (Year 1)",
        "subject_aliases_json": json.dumps(["mathematics", "maths", "mpc maths", "గణితం"]),
        "medium": "bilingual",
        "unit_name": "Trigonometry & Algebra (First Year)",
        "chapter_number": 1,
        "chapter_title": "Trigonometric Functions & Identities (Inter 1st Year MPC)",
        "chapter_title_telugu": "త్రికోణమితీయ ప్రమేయాలు (ఇంటర్ మొదటి సంవత్సరం MPC)",
        "topic_title": "Trigonometric Functions and Equations",
        "topic_aliases_json": json.dumps(["trigonometry", "trigonometric functions", "mpc maths", "maths", "త్రికోణమితి"]),
        "learning_outcomes_json": json.dumps([
            "Apply compound-angle and multiple-angle trigonometric identities cleanly",
            "Solve trigonometric equations within BIEAP First Year MPC scope",
        ]),
        "verified_formulas_json": json.dumps(["\\sin^2\\theta + \\cos^2\\theta = 1", "\\sin(A+B) = \\sin A \\cos B + \\cos A \\sin B"]),
        "verification_status": "verified_official",
        "legacy_topic_id": None,
    },
    # AP Intermediate Second Year BiPC Botany (strictly distinct from MPC and Year 1)
    {
        "id": "cent_apinter_y2_bipc_botany",
        "document_id": "cdoc_ap_inter_y2_current",
        "board_code": "ap_intermediate",
        "academic_year": CURRENT_ACADEMIC_YEAR,
        "grade_num": 2,
        "pathway": "ap_inter_year2",
        "stream_code": "BiPC",
        "subject_name": "Botany (Year 2)",
        "subject_aliases_json": json.dumps(["botany", "bipc botany", "వృక్ష శాస్త్రం", "vruksha shastram"]),
        "medium": "bilingual",
        "unit_name": "Plant Physiology (Second Year)",
        "chapter_number": 1,
        "chapter_title": "Plant Physiology: Photosynthesis & Respiration (Inter 2nd Year BiPC)",
        "chapter_title_telugu": "మొక్కల శరీరధర్మ శాస్త్రం: కిరణజన్య సంయోగక్రియ (ఇంటర్ 2వ సంవత్సరం BiPC)",
        "topic_title": "Botany Plant Physiology",
        "topic_aliases_json": json.dumps(["botany", "plant physiology", "c3 c4 cycle", "photosynthesis", "bipc botany", "వృక్ష శాస్త్రం"]),
        "learning_outcomes_json": json.dumps([
            "Compare C3 (Calvin) and C4 (Hatch-Slack) pathways at BIEAP Second Year BiPC depth",
            "Analyze photorespiration, chemiosmotic ATP synthesis, and oxidative phosphorylation",
        ]),
        "verified_formulas_json": json.dumps(["6CO_2 + 12H_2O \\xrightarrow{light} C_6H_{12}O_6 + 6H_2O + 6O_2"]),
        "verification_status": "verified_official",
        "legacy_topic_id": None,
    },
]


def derive_board_pathway(board_code: str, class_or_year: int) -> Tuple[str, str]:
    """
    Determine exact pathway identifier and human-readable label.
    Strictly preserves CISCE Pre-school-8 vs ICSE (9-10) vs ISC (11-12) and Inter Year 1 vs Year 2.
    """
    if board_code == "ap_ssc":
        if 1 <= class_or_year <= 5:
            return "ap_ssc_primary", "AP SCERT Primary (Classes 1-5)"
        if 6 <= class_or_year <= 8:
            return "ap_ssc_upper_primary", "AP SCERT Upper Primary (Classes 6-8)"
        return "ap_ssc_secondary", "AP SSC Secondary (Classes 9-10)"

    if board_code == "ts_ssc":
        if 1 <= class_or_year <= 2:
            return "ts_ssc_foundational", "TS SCERT Foundational Primary (Classes 1-2)"
        if 3 <= class_or_year <= 5:
            return "ts_ssc_preparatory", "TS SCERT Primary (Classes 3-5)"
        if 6 <= class_or_year <= 8:
            return "ts_ssc_upper_primary", "TS SCERT Upper Primary (Classes 6-8)"
        return "ts_ssc_secondary", "Telangana SSC Secondary (Classes 9-10)"

    if board_code == "cbse":
        if 1 <= class_or_year <= 5:
            return "cbse_primary", "CBSE Primary (Classes 1-5)"
        if 6 <= class_or_year <= 8:
            return "cbse_middle", "CBSE Middle Stage (Classes 6-8)"
        if 9 <= class_or_year <= 10:
            return "cbse_secondary", "CBSE Secondary (Classes 9-10)"
        return "cbse_senior_secondary", "CBSE Senior Secondary (Classes 11-12)"

    if board_code == "cisce":
        if 0 <= class_or_year <= 8:
            return "cisce_preschool_8", "CISCE Curriculum (Pre-school–Class 8)"
        if 9 <= class_or_year <= 10:
            return "icse", "ICSE Examination (Classes 9-10)"
        return "isc", "ISC Examination (Classes 11-12)"

    if board_code == "ap_intermediate":
        if class_or_year == 1:
            return "ap_inter_year1", "AP Intermediate First Year"
        return "ap_inter_year2", "AP Intermediate Second Year"

    if board_code == "ts_intermediate":
        if class_or_year == 1:
            return "ts_inter_year1", "TS Intermediate First Year (TGBIE Future Scope)"
        return "ts_inter_year2", "TS Intermediate Second Year (TGBIE Future Scope)"

    return f"{board_code}_general", f"{board_code.upper()}"


def format_class_label(board_code: str, class_or_year: int) -> str:
    if board_code in ("ap_intermediate", "ts_intermediate"):
        return "First Year" if class_or_year == 1 else "Second Year"
    if board_code == "cisce" and class_or_year == 0:
        return "Pre-school"
    return f"Class {class_or_year}"


def get_subjects_for_board_class_stream(
    board_code: str,
    class_or_year: int,
    stream_code: Optional[str] = None,
) -> List[str]:
    board = BOARD_REGISTRY.get(board_code)
    if not board:
        return []
    for _band_key, band in (board.get("subjects_by_band") or {}).items():
        if class_or_year not in (band.get("grades") or []):
            continue
        req_stream = band.get("stream")
        if req_stream is not None:
            if stream_code and req_stream.lower() == stream_code.lower():
                return list(band.get("subjects") or [])
        else:
            return list(band.get("subjects") or [])
    return []


def validate_curriculum_selection(
    *,
    board_code: str,
    academic_year: str,
    class_or_year: int,
    stream_code: Optional[str] = None,
    subjects: Optional[List[str]] = None,
    medium: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate board, academic year, class/year, pathway, stream, subjects, and medium cleanly."""
    b_code = str(board_code or "").strip().lower()
    if b_code not in BOARD_REGISTRY:
        raise ValueError(f"Unsupported board '{board_code}'. Supported: {sorted(BOARD_REGISTRY.keys())}")
    board = BOARD_REGISTRY[b_code]

    ay = str(academic_year or board["default_academic_year"]).strip()
    if not re.fullmatch(r"20\d{2}-20\d{2}", ay):
        raise ValueError("academic_year must follow YYYY-YYYY format (e.g. '2026-2027').")

    if isinstance(class_or_year, bool) or not isinstance(class_or_year, int):
        raise ValueError("class_or_year must be an integer.")
    if class_or_year not in board["classes"]:
        raise ValueError(
            f"Invalid class_or_year={class_or_year} for board '{b_code}'. Allowed: {board['classes']}"
        )

    allowed_streams = (board.get("streams_by_grade") or {}).get(class_or_year)
    norm_stream: Optional[str] = None
    if allowed_streams:
        if not stream_code:
            raise ValueError(
                f"Stream is required for {board['board_name']} {format_class_label(b_code, class_or_year)}. Allowed: {allowed_streams}"
            )
        match_stream = next((s for s in allowed_streams if s.lower() == stream_code.strip().lower()), None)
        if not match_stream:
            raise ValueError(
                f"Invalid stream '{stream_code}' for {b_code} {class_or_year}. Allowed: {allowed_streams}"
            )
        norm_stream = match_stream
    elif stream_code is not None and str(stream_code).strip():
        raise ValueError(
            f"Stream '{stream_code}' is not applicable to {board['board_name']} {format_class_label(b_code, class_or_year)}."
        )

    available_subjects = get_subjects_for_board_class_stream(b_code, class_or_year, norm_stream)
    if subjects is not None and len(subjects) > 0:
        clean_subjs: List[str] = []
        avail_lower = {s.lower(): s for s in available_subjects}
        for s in subjects:
            s_clean = str(s or "").strip()
            if s_clean.lower() in avail_lower:
                if avail_lower[s_clean.lower()] not in clean_subjs:
                    clean_subjs.append(avail_lower[s_clean.lower()])
            else:
                raise ValueError(
                    f"Subject '{s_clean}' is not configured for {board['board_name']} "
                    f"{format_class_label(b_code, class_or_year)}"
                    + (f" ({norm_stream})" if norm_stream else "")
                    + f". Available subjects: {available_subjects}"
                )
    else:
        clean_subjs = list(available_subjects)

    eff_medium = str(medium or board["mediums"][0]).strip()
    if eff_medium not in ("en-IN", "te-IN", "tanglish", "bilingual", "hi-IN"):
        raise ValueError("Unsupported medium.")

    pathway, pathway_label = derive_board_pathway(b_code, class_or_year)
    return {
        "board_code": b_code,
        "board_name": board["board_name"],
        "academic_year": ay,
        "class_or_year": class_or_year,
        "class_label": format_class_label(b_code, class_or_year),
        "pathway": pathway,
        "pathway_label": pathway_label,
        "stream_code": norm_stream,
        "selected_subjects": clean_subjs,
        "available_subjects": available_subjects,
        "medium": eff_medium,
        "official_url": board["official_url"],
    }


async def sync_official_curriculum_registry(session: AsyncSession) -> None:
    """Idempotently populate multi-board official curriculum documents and entries."""
    existing_doc_rows = (
        await session.execute(select(CurriculumDocument))
    ).scalars().all()
    existing_docs_by_id = {doc.id: doc for doc in existing_doc_rows}
    now = datetime.now(timezone.utc)
    for d in _PHASE_P_OFFICIAL_DOCUMENTS:
        leg_src_id = d.get("legacy_source_id")
        if leg_src_id:
            src_exists = await session.get(CurriculumSource, leg_src_id)
            if src_exists is None:
                leg_src_id = None

        existing_doc = existing_docs_by_id.get(d["id"])
        if existing_doc is not None:
            # Heal pre-Phase-Z AP/TS cross-state source contamination without deleting history
            if existing_doc.board_code == "ap_ssc" and (
                existing_doc.legacy_source_id == "src_scert_telangana_2024"
                or (
                    existing_doc.legacy_source_id
                    and "telangana" in existing_doc.legacy_source_id.lower()
                )
            ):
                existing_doc.legacy_source_id = leg_src_id
            if existing_doc.id == "cdoc_ap_ssc_superseded_2024" and existing_doc.document_title != d["document_title"]:
                existing_doc.document_title = d["document_title"]
            if (
                existing_doc.board_code == "ap_intermediate"
                and existing_doc.legacy_source_id == "src_telugu_akademi_inter_2024"
            ):
                existing_doc.legacy_source_id = leg_src_id
            continue

        session.add(
            CurriculumDocument(
                id=d["id"],
                board_code=d["board_code"],
                board_name=d["board_name"],
                jurisdiction=d["jurisdiction"],
                pathway=d["pathway"],
                academic_year=d["academic_year"],
                class_or_year_label=d["class_or_year_label"],
                grade_num=d["grade_num"],
                stream_code=d.get("stream_code"),
                subject_name=d["subject_name"],
                medium=d["medium"],
                document_title=d["document_title"],
                official_url=d["official_url"],
                publication_date=d.get("publication_date"),
                verification_status=d["verification_status"],
                lifecycle_status=d["lifecycle_status"],
                version=int(d.get("version") or 1),
                legacy_source_id=leg_src_id,
                ingested_at=now,
            )
        )
    await session.flush()

    existing_entries = set(
        (await session.execute(select(CurriculumEntry.id))).scalars().all()
    )
    for e in _PHASE_P_ENTRIES:
        if e["id"] in existing_entries:
            continue
        leg_tid = e.get("legacy_topic_id")
        if leg_tid:
            top_exists = await session.get(Topic, leg_tid)
            if top_exists is None:
                leg_tid = None
        session.add(
            CurriculumEntry(
                id=e["id"],
                document_id=e["document_id"],
                board_code=e["board_code"],
                academic_year=e["academic_year"],
                grade_num=e["grade_num"],
                pathway=e["pathway"],
                stream_code=e.get("stream_code"),
                subject_name=e["subject_name"],
                subject_aliases_json=e.get("subject_aliases_json"),
                medium=e["medium"],
                unit_name=e.get("unit_name"),
                chapter_number=e["chapter_number"],
                chapter_title=e["chapter_title"],
                chapter_title_telugu=e.get("chapter_title_telugu"),
                topic_title=e["topic_title"],
                topic_aliases_json=e.get("topic_aliases_json"),
                learning_outcomes_json=e.get("learning_outcomes_json") or "[]",
                verified_formulas_json=e.get("verified_formulas_json"),
                verification_status=e["verification_status"],
                legacy_topic_id=leg_tid,
            )
        )
    await session.flush()


def get_board_catalog() -> Dict[str, Any]:
    """Return structured, honest board catalog with explicit state grouping for UI setup and documentation."""
    from backend.app.services.textbook_knowledge_service import SUPPORTED_STATES, board_to_state_code

    boards_out = []
    for b_code, b in BOARD_REGISTRY.items():
        pathways = []
        for cls_num in b["classes"]:
            pw, pw_label = derive_board_pathway(b_code, cls_num)
            streams = (b.get("streams_by_grade") or {}).get(cls_num) or [None]
            for st in streams:
                pathways.append(
                    {
                        "class_or_year": cls_num,
                        "class_label": format_class_label(b_code, cls_num),
                        "pathway": pw,
                        "pathway_label": pw_label,
                        "stream_code": st,
                        "subjects": get_subjects_for_board_class_stream(b_code, cls_num, st),
                    }
                )
        boards_out.append(
            {
                "board_code": b_code,
                "board_name": b["board_name"],
                "jurisdiction": b["jurisdiction"],
                "state_code": board_to_state_code(b_code),
                "education_level": b["education_level"],
                "future_scope": bool(b.get("future_scope", False)),
                "default_academic_year": b["default_academic_year"],
                "academic_years": b["academic_years"],
                "mediums": b["mediums"],
                "official_url": b["official_url"],
                "class_options": pathways,
            }
        )
    return {
        "current_academic_year": CURRENT_ACADEMIC_YEAR,
        "states": [dict(s) for s in SUPPORTED_STATES.values()],
        "boards": boards_out,
        "extensible_future_boards": ["ts_intermediate"],
    }


def _default_profile_from_student(student: Student) -> Dict[str, Any]:
    from backend.app.services.textbook_knowledge_service import board_to_state_code

    if student.education_level == "intermediate":
        board_code = "ap_intermediate"
        stream_code = student.group_stream or "MPC"
        cls_val = int(student.grade_or_year or 1)
    else:
        board_code = "ap_ssc"
        stream_code = None
        cls_val = int(student.grade_or_year or 10)
    validated = validate_curriculum_selection(
        board_code=board_code,
        academic_year=CURRENT_ACADEMIC_YEAR,
        class_or_year=cls_val,
        stream_code=stream_code,
        medium=student.preferred_language or "te-IN",
    )
    return {
        "student_id": student.id,
        "is_explicit": False,
        "state_code": board_to_state_code(board_code),
        **validated,
        "previous_profile": None,
        "updated_at": None,
    }


async def get_student_curriculum_profile(
    session: AsyncSession,
    *,
    student_id: str,
) -> Dict[str, Any]:
    student = await session.get(Student, student_id)
    if student is None:
        raise ValueError(f"Student {student_id} not found.")
    row = (
        await session.execute(
            select(StudentCurriculumProfile)
            .where(StudentCurriculumProfile.student_id == student_id)
            .execution_options(populate_existing=True)
        )
    ).scalar_one_or_none()
    if row is None:
        return _default_profile_from_student(student)

    board = BOARD_REGISTRY.get(row.board_code) or {}
    _, pw_label = derive_board_pathway(row.board_code, row.class_or_year)
    try:
        subjs = json.loads(row.selected_subjects_json or "[]")
        if not isinstance(subjs, list):
            subjs = []
    except Exception:
        subjs = []
    try:
        prev = json.loads(row.previous_profile_json) if row.previous_profile_json else None
    except Exception:
        prev = None
    from backend.app.services.textbook_knowledge_service import board_to_state_code

    return {
        "student_id": row.student_id,
        "is_explicit": True,
        "state_code": board_to_state_code(row.board_code),
        "board_code": row.board_code,
        "board_name": board.get("board_name", row.board_code.upper()),
        "academic_year": row.academic_year,
        "class_or_year": row.class_or_year,
        "class_label": row.class_label,
        "pathway": row.pathway,
        "pathway_label": pw_label,
        "stream_code": row.stream_code,
        "selected_subjects": subjs,
        "available_subjects": get_subjects_for_board_class_stream(
            row.board_code, row.class_or_year, row.stream_code
        ),
        "medium": row.medium,
        "official_url": board.get("official_url"),
        "previous_profile": prev,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


async def upsert_student_curriculum_profile(
    session: AsyncSession,
    *,
    student_id: str,
    board_code: str,
    state_code: Optional[str] = None,
    academic_year: Optional[str] = None,
    class_or_year: int,
    stream_code: Optional[str] = None,
    subjects: Optional[List[str]] = None,
    medium: Optional[str] = None,
    confirm_change: bool = False,
) -> Dict[str, Any]:
    """
    Validate and save a student's curriculum selection without altering historical progress.
    Requires explicit confirmation (`confirm_change=True`) when switching board/class/year/stream
    on an already explicitly configured profile.
    """
    from backend.app.services.textbook_knowledge_service import validate_state_board_pair

    student = await session.get(Student, student_id)
    if student is None:
        raise ValueError(f"Student {student_id} not found.")

    eff_ay = academic_year or CURRENT_ACADEMIC_YEAR
    validated = validate_curriculum_selection(
        board_code=board_code,
        academic_year=eff_ay,
        class_or_year=class_or_year,
        stream_code=stream_code,
        subjects=subjects,
        medium=medium or student.preferred_language,
    )
    validate_state_board_pair(state_code, validated["board_code"])

    existing = (
        await session.execute(
            select(StudentCurriculumProfile).where(
                StudentCurriculumProfile.student_id == student_id
            )
        )
    ).scalar_one_or_none()

    if existing is not None:
        tier_changed = (
            existing.board_code != validated["board_code"]
            or existing.academic_year != validated["academic_year"]
            or existing.class_or_year != validated["class_or_year"]
            or (existing.stream_code or None) != (validated["stream_code"] or None)
        )
        if tier_changed and not confirm_change:
            cur_profile = await get_student_curriculum_profile(session, student_id=student_id)
            return {
                "updated": False,
                "requires_confirmation": True,
                "message": (
                    "Changing board, academic year, class, or stream will update future lessons and quizzes "
                    "while safely preserving your historical mastery and progress."
                ),
                "current_profile": cur_profile,
                "proposed_profile": validated,
            }

    prev_snapshot_json: Optional[str] = None
    if existing is not None:
        prev_snapshot_json = json.dumps(
            {
                "board_code": existing.board_code,
                "academic_year": existing.academic_year,
                "class_or_year": existing.class_or_year,
                "stream_code": existing.stream_code,
                "pathway": existing.pathway,
                "changed_at": datetime.now(timezone.utc).isoformat(),
            },
            separators=(",", ":"),
        )

    now = datetime.now(timezone.utc)
    insert_fn = pg_insert if get_session_dialect_name(session) == "postgresql" else sqlite_insert
    stmt = insert_fn(StudentCurriculumProfile).values(
        id=f"scp_{uuid.uuid4().hex[:12]}",
        student_id=student_id,
        board_code=validated["board_code"],
        academic_year=validated["academic_year"],
        class_or_year=validated["class_or_year"],
        class_label=validated["class_label"],
        pathway=validated["pathway"],
        stream_code=validated["stream_code"],
        selected_subjects_json=json.dumps(validated["selected_subjects"]),
        medium=validated["medium"],
        previous_profile_json=prev_snapshot_json,
        created_at=now,
        updated_at=now,
    ).on_conflict_do_update(
        index_elements=["student_id"],
        set_={
            "board_code": validated["board_code"],
            "academic_year": validated["academic_year"],
            "class_or_year": validated["class_or_year"],
            "class_label": validated["class_label"],
            "pathway": validated["pathway"],
            "stream_code": validated["stream_code"],
            "selected_subjects_json": json.dumps(validated["selected_subjects"]),
            "medium": validated["medium"],
            "previous_profile_json": prev_snapshot_json,
            "updated_at": now,
        },
    )
    await session.execute(stmt)

    # Keep base Student tier fields synchronized when compatible with chk_student_education_tier
    if validated["board_code"] in ("ap_intermediate", "ts_intermediate") and validated["stream_code"] in ("MPC", "BiPC"):
        student.education_level = "intermediate"
        student.grade_or_year = validated["class_or_year"]
        student.group_stream = validated["stream_code"]
    elif validated["board_code"] not in ("ap_intermediate", "ts_intermediate") and 1 <= validated["class_or_year"] <= 10:
        student.education_level = "school"
        student.grade_or_year = validated["class_or_year"]
        student.group_stream = None

    await session.flush()
    profile_out = await get_student_curriculum_profile(session, student_id=student_id)
    return {
        "updated": True,
        "requires_confirmation": False,
        "profile": profile_out,
    }


async def list_curriculum_documents(
    session: AsyncSession,
    *,
    board_code: Optional[str] = None,
    academic_year: Optional[str] = None,
    include_superseded: bool = False,
) -> List[Dict[str, Any]]:
    await sync_official_curriculum_registry(session)
    stmt = select(CurriculumDocument)
    if board_code:
        stmt = stmt.where(CurriculumDocument.board_code == board_code)
    if academic_year:
        stmt = stmt.where(CurriculumDocument.academic_year == academic_year)
    if not include_superseded:
        stmt = stmt.where(CurriculumDocument.lifecycle_status != "superseded")
    stmt = stmt.order_by(CurriculumDocument.board_code, CurriculumDocument.grade_num)
    rows = (await session.execute(stmt)).scalars().all()
    return [
        {
            "document_id": r.id,
            "board_code": r.board_code,
            "board_name": r.board_name,
            "jurisdiction": r.jurisdiction,
            "pathway": r.pathway,
            "academic_year": r.academic_year,
            "class_or_year_label": r.class_or_year_label,
            "grade_num": r.grade_num,
            "stream_code": r.stream_code,
            "subject_name": r.subject_name,
            "medium": r.medium,
            "document_title": r.document_title,
            "official_url": r.official_url,
            "publication_date": r.publication_date,
            "verification_status": r.verification_status,
            "lifecycle_status": r.lifecycle_status,
            "version": r.version,
        }
        for r in rows
    ]


def parse_curriculum_query(query: str) -> Dict[str, Any]:
    """
    Deterministically parse explicit board, class/year, pathway, stream, subject,
    and academic-year cues from English, Telugu, or Tanglish queries.
    """
    q = str(query or "").strip()
    q_low = q.lower()

    board_hint: Optional[str] = None
    pathway_hint: Optional[str] = None
    if re.search(r"\b(tgbie|tsbie|ts\s*inter(?:mediate)?|telangana\s*inter(?:mediate)?)\b", q_low) or "తెలంగాణ ఇంటర్" in q_low:
        board_hint = "ts_intermediate"
    elif re.search(r"\b(ts\s*ssc|ts\s*scert|telangana\s*ssc|telangana\s*scert|scert\s*telangana|scert\s*ts)\b", q_low):
        board_hint = "ts_ssc"
    elif re.search(r"\b(ap\s*ssc|ap\s*scert|andhra\s*pradesh\s*ssc|scert\s*ap)\b", q_low):
        board_hint = "ap_ssc"
    elif re.search(r"\b(cbse|ncert)\b", q_low):
        board_hint = "cbse"
    elif re.search(r"\b(isc)\b", q_low):
        board_hint = "cisce"
        pathway_hint = "isc"
    elif re.search(r"\b(icse)\b", q_low):
        board_hint = "cisce"
        pathway_hint = "icse"
    elif re.search(r"\b(cisce)\b", q_low):
        board_hint = "cisce"
    elif re.search(r"\b(bieap|ap\s*inter(?:mediate)?|intermediate|inter)\b", q_low) or "ఇంటర్మీడియట్" in q_low or "ఇంటర్" in q_low:
        board_hint = "ap_intermediate"

    stream_hint: Optional[str] = None
    if re.search(r"\bmpc\b", q_low):
        stream_hint = "MPC"
    elif re.search(r"\bbipc\b", q_low):
        stream_hint = "BiPC"
    elif re.search(r"\bcommerce\b", q_low):
        stream_hint = "Commerce"
    elif re.search(r"\bhumanities\b", q_low):
        stream_hint = "Humanities"

    class_hint: Optional[int] = None
    if re.search(r"\b(?:pre[-\s]?school|lkg|ukg|nursery)\b", q_low):
        class_hint = 0
        if board_hint is None:
            board_hint = "cisce"
    elif re.search(r"\b(?:first[-\s]?year|1st[-\s]?year|year\s*1)\b", q_low) or "మొదటి సంవత్సరం" in q_low:
        class_hint = 1
        if board_hint is None:
            board_hint = "ap_intermediate"
    elif re.search(r"\b(?:second[-\s]?year|2nd[-\s]?year|year\s*2)\b", q_low) or "రెండవ సంవత్సరం" in q_low:
        class_hint = 2
        if board_hint is None:
            board_hint = "ap_intermediate"
    else:
        m_cls = re.search(r"\bclass\s*(\d{1,2})\b", q_low) or re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\s*(?:class|grade|std)\b", q_low)
        if not m_cls:
            m_te = re.search(r"(\d{1,2})వ\s*తరగతి", q)
            m_cls = m_te
        if m_cls:
            num = int(m_cls.group(1))
            if 1 <= num <= 12:
                class_hint = num

    ay_match = re.search(r"\b(20\d{2}-20\d{2})\b", q)
    academic_year_hint = ay_match.group(1) if ay_match else None

    return {
        "board_hint": board_hint,
        "pathway_hint": pathway_hint,
        "class_hint": class_hint,
        "stream_hint": stream_hint,
        "academic_year_hint": academic_year_hint,
    }


def _strip_board_class_wrappers(query: str) -> str:
    cleaned = re.sub(
        r"\b(?:ap\s*ssc|ap\s*scert|ts\s*ssc|ts\s*scert|telangana\s*ssc|telangana\s*scert|scert\s*telangana|scert\s*ts|"
        r"cbse|ncert|cisce|icse|isc|bieap|tgbie|tsbie|ap\s*inter(?:mediate)?|ts\s*inter(?:mediate)?|"
        r"telangana\s*inter(?:mediate)?|intermediate|inter|"
        r"first[-\s]?year|1st[-\s]?year|second[-\s]?year|2nd[-\s]?year|mpc|bipc|class\s*\d{1,2}|\d{1,2}(?:st|nd|rd|th)\s*class)\b",
        " ",
        query or "",
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\d{1,2}వ\s*తరగతి|తెలంగాణ\s*ఇంటర్|ఇంటర్మీడియట్|మొదటి సంవత్సరం|రెండవ సంవత్సరం", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


async def resolve_board_aware_curriculum_context(
    session: AsyncSession,
    *,
    query: str,
    student_id: Optional[str] = None,
    student_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Resolve both student's saved multi-board profile AND any explicit board/class/stream
    topic match cleanly without mixing boards or fabricating unverified syllabi.
    """
    await sync_official_curriculum_registry(session)
    saved_profile: Optional[Dict[str, Any]] = None
    if student_id:
        try:
            saved_profile = await get_student_curriculum_profile(session, student_id=student_id)
        except Exception:
            saved_profile = None

    parsed = parse_curriculum_query(query)
    eff_board = parsed["board_hint"] or (saved_profile.get("board_code") if saved_profile else None)
    eff_class = parsed["class_hint"] if parsed["class_hint"] is not None else (saved_profile.get("class_or_year") if saved_profile else None)
    eff_stream = parsed["stream_hint"] or (
        saved_profile.get("stream_code")
        if (saved_profile and parsed["board_hint"] in (None, saved_profile.get("board_code")))
        else None
    )
    eff_ay = parsed["academic_year_hint"] or (saved_profile.get("academic_year") if saved_profile else CURRENT_ACADEMIC_YEAR)

    # Guard CISCE pathway accuracy: 0-8 must NEVER resolve as ICSE; 11-12 must resolve as ISC
    pathway_label: Optional[str] = None
    pathway_code: Optional[str] = None
    if eff_board and eff_class is not None:
        pathway_code, pathway_label = derive_board_pathway(eff_board, eff_class)
        # Check for student explicitly mislabeling e.g. "ICSE Class 7"
        if parsed["pathway_hint"] == "icse" and eff_class <= 8:
            pathway_code, pathway_label = derive_board_pathway("cisce", eff_class)
        elif parsed["pathway_hint"] == "isc" and eff_class <= 10:
            pathway_code, pathway_label = derive_board_pathway("cisce", eff_class)

    core_topic = normalize_query_text(extract_core_topic_phrase(_strip_board_class_wrappers(query)))
    full_norm = normalize_query_text(query)

    # Query board-scoped curriculum_entries strictly matching board + grade (+ stream when specified)
    matched_entry: Optional[CurriculumEntry] = None
    doc_info: Optional[CurriculumDocument] = None

    stmt = (
        select(CurriculumEntry, CurriculumDocument)
        .join(CurriculumDocument, CurriculumEntry.document_id == CurriculumDocument.id)
        .where(
            CurriculumDocument.lifecycle_status != "superseded",
            CurriculumDocument.verification_status != "rejected",
            CurriculumEntry.verification_status.in_(["verified_official", "pending_verification"]),
        )
    )
    if eff_board:
        stmt = stmt.where(CurriculumEntry.board_code == eff_board)
    if eff_class is not None:
        stmt = stmt.where(CurriculumEntry.grade_num == eff_class)
    if eff_stream:
        stmt = stmt.where(
            (CurriculumEntry.stream_code == eff_stream) | (CurriculumEntry.stream_code.is_(None))
        )
    if eff_ay:
        stmt = stmt.where(CurriculumEntry.academic_year == eff_ay)

    cand_rows = (await session.execute(stmt)).all()

    best_score = 0.0
    for entry, doc in cand_rows:
        aliases: List[str] = [entry.topic_title, entry.chapter_title]
        if entry.chapter_title_telugu:
            aliases.append(entry.chapter_title_telugu)
        try:
            aliases.extend(json.loads(entry.topic_aliases_json or "[]"))
            if parsed["board_hint"] or parsed["stream_hint"]:
                aliases.extend(json.loads(entry.subject_aliases_json or "[]"))
        except Exception:
            pass
        if parsed["board_hint"] or parsed["stream_hint"]:
            aliases.append(entry.subject_name)

        entry_score = 0.0
        for al in aliases:
            n_al = normalize_query_text(str(al))
            if not n_al or len(n_al) < 3:
                continue
            if core_topic == n_al:
                entry_score = max(entry_score, 1.0)
            elif n_al in core_topic or (len(core_topic) >= 4 and core_topic in n_al):
                entry_score = max(entry_score, 0.9)
            elif n_al in full_norm:
                entry_score = max(entry_score, 0.85)
            else:
                q_toks = set(core_topic.split())
                a_toks = set(n_al.split())
                if q_toks and a_toks and (q_toks & a_toks):
                    overlap = len(q_toks & a_toks) / max(len(a_toks), 1)
                    if overlap >= 0.5:
                        entry_score = max(entry_score, 0.72 + 0.1 * overlap)

        effective_score = (
            entry_score + (0.02 if entry.verification_status == "verified_official" else 0.0)
            if entry_score >= 0.70
            else entry_score
        )
        if effective_score > best_score:
            best_score = effective_score
            matched_entry = entry
            doc_info = doc

    board_meta = BOARD_REGISTRY.get(eff_board or "") or {}
    if matched_entry is not None and doc_info is not None and best_score >= 0.70:
        try:
            outcomes = json.loads(matched_entry.learning_outcomes_json or "[]")
        except Exception:
            outcomes = []
        try:
            entry_meta = json.loads(matched_entry.metadata_json or "{}")
            if not isinstance(entry_meta, dict):
                entry_meta = {}
        except Exception:
            entry_meta = {}
        _, pw_l = derive_board_pathway(matched_entry.board_code, matched_entry.grade_num)
        return {
            "status": "resolved",
            "source_board": matched_entry.board_code,
            "board_name": board_meta.get("board_name", matched_entry.board_code.upper()),
            "academic_year": matched_entry.academic_year,
            "class_or_year": matched_entry.grade_num,
            "class_label": format_class_label(matched_entry.board_code, matched_entry.grade_num),
            "pathway": matched_entry.pathway,
            "pathway_label": pw_l,
            "stream_code": matched_entry.stream_code,
            "subject_name": matched_entry.subject_name,
            "medium": saved_profile.get("medium") if saved_profile else matched_entry.medium,
            "unit_name": matched_entry.unit_name,
            "chapter_title": matched_entry.chapter_title,
            "chapter_title_telugu": matched_entry.chapter_title_telugu,
            "topic_title": matched_entry.topic_title,
            "source_page": entry_meta.get("source_page"),
            "learning_outcomes": outcomes[:4],
            "verified_formulas_json": matched_entry.verified_formulas_json,
            "legacy_topic_id": matched_entry.legacy_topic_id,
            "verification_status": matched_entry.verification_status,
            "official_url": doc_info.official_url,
            "student_profile": saved_profile,
            "cross_board_override": bool(
                saved_profile
                and parsed["board_hint"]
                and parsed["board_hint"] != saved_profile.get("board_code")
            ),
        }

    # Fallback: resolve against existing verified DB topics scoped safely to StudentCurriculumProfile
    # Never fall back to legacy NCERT stubs as verified_official for Telangana boards until official PDFs are ingested.
    base_res = None
    ts_board_pending = eff_board in ("ts_ssc", "ts_intermediate")
    if not ts_board_pending and (
        not parsed["board_hint"] or (saved_profile and parsed["board_hint"] == saved_profile.get("board_code"))
    ):
        base_res = await CurriculumTopicResolver.resolve_topic(
            session=session,
            query=_strip_board_class_wrappers(query) or query,
            student_id=student_id,
            student_context=student_context,
        )

    return {
        "status": (
            base_res.status
            if base_res
            else ("pending_verification" if (cand_rows or ts_board_pending) else "not_found")
        ),
        "source_board": eff_board or (saved_profile.get("board_code") if saved_profile else None),
        "board_name": board_meta.get("board_name") if board_meta else (saved_profile.get("board_name") if saved_profile else None),
        "academic_year": eff_ay,
        "class_or_year": eff_class,
        "class_label": format_class_label(eff_board or "ap_ssc", eff_class) if eff_class is not None else None,
        "pathway": pathway_code,
        "pathway_label": pathway_label,
        "stream_code": eff_stream,
        "subject_name": base_res.subject_name if base_res else None,
        "medium": saved_profile.get("medium") if saved_profile else None,
        "chapter_title": base_res.topic_title if base_res else None,
        "chapter_title_telugu": base_res.chapter_title_telugu if base_res else None,
        "topic_title": base_res.topic_title if base_res else None,
        "learning_outcomes": [],
        "verified_formulas_json": None,
        "legacy_topic_id": base_res.topic_id if (base_res and base_res.status == "resolved") else None,
        "verification_status": (
            "verified_official"
            if (not ts_board_pending and base_res and base_res.status == "resolved")
            else "pending_verification"
        ),
        "official_url": board_meta.get("official_url"),
        "student_profile": saved_profile,
        "cross_board_override": bool(
            saved_profile
            and parsed["board_hint"]
            and parsed["board_hint"] != saved_profile.get("board_code")
        ),
        "legacy_resolution": base_res.model_dump() if base_res else None,
    }


def format_curriculum_grounding_context(
    state: Dict[str, Any],
    agent_role: str = "teaching_agent",
) -> str:
    """
    Build a concise, conditional, board-accurate curriculum slice for prompts
    without dumping full-board syllabi or conflating boards/streams.
    """
    bc = state.get("board_curriculum_context")
    if not isinstance(bc, dict) or not (bc.get("board_name") or bc.get("student_profile")):
        return ""

    prof = bc.get("student_profile") if isinstance(bc.get("student_profile"), dict) else {}
    board_name = bc.get("board_name") or prof.get("board_name")
    pathway = bc.get("pathway_label") or prof.get("pathway_label")
    ay = bc.get("academic_year") or prof.get("academic_year") or CURRENT_ACADEMIC_YEAR
    cls_lbl = bc.get("class_label") or prof.get("class_label")
    stream = bc.get("stream_code") or prof.get("stream_code")
    subj = bc.get("subject_name")
    verif = bc.get("verification_status") or "verified_official"
    chapter = bc.get("chapter_title") or state.get("active_topic_name")
    source_page = bc.get("source_page")
    outcomes = bc.get("learning_outcomes") or []

    header_parts = [p for p in [board_name, pathway, cls_lbl, stream, f"Session {ay}"] if p]
    lines = [f"- Board Context: {' | '.join(header_parts)}"]
    if subj or chapter:
        page_note = f" (p. {source_page})" if isinstance(source_page, int) and source_page >= 1 else ""
        lines.append(f"- Focus Subject/Chapter: {subj or 'General'} -> {chapter or 'Session Scope'}{page_note}")
    if bc.get("cross_board_override"):
        lines.append(
            f"- Source Attribution Rule: Student asked specifically about {board_name}; "
            "identify the source board clearly and do not mix it with other boards."
        )
    else:
        lines.append(
            "- Syllabus Isolation Rule: Align strictly to this board, academic year, and pathway; "
            "never assume CBSE, ICSE, ISC, AP SSC, and BIEAP syllabi or exam blueprints are identical."
        )

    if verif != "verified_official":
        lines.append(
            "- Verification Caution: Chapter-level official PDF is pending verification; "
            "never state unverified topics as officially finalized or fabricate marks/weightage."
        )
    else:
        lines.append("- Grounding Status: Verified official board syllabus document.")

    if agent_role in ("teaching_agent", "quiz_agent", "evaluation_agent") and outcomes:
        lines.append(f"- Target Outcomes: {'; '.join(str(o)[:120] for o in outcomes[:3])}")
    elif agent_role == "study_planner" and prof.get("selected_subjects"):
        lines.append(
            f"- Enrolled Subjects: {', '.join(str(s) for s in prof['selected_subjects'][:6])}"
        )
    elif agent_role in ("performance_analyst", "student_mentor") and prof.get("selected_subjects"):
        lines.append(
            f"- Board Pathway Tracking: {pathway or board_name} ({len(prof['selected_subjects'])} selected subjects)"
        )

    from backend.app.services.textbook_knowledge_service import format_textbook_citations_for_agent

    passage_block = format_textbook_citations_for_agent(state.get("textbook_passages"), agent_role)
    return "Verified Multi-Board Curriculum Grounding:\n" + "\n".join(lines) + "\n" + passage_block


async def audit_curriculum_provenance_isolation(session: AsyncSession) -> Dict[str, Any]:
    """
    Phase Z provenance audit:
    1. Verify strict AP/TS isolation across CurriculumDocument and CurriculumSource records.
    2. Flag questionable legacy sources/topics (e.g., NCERT English + SCERT TS translation stub,
       or combined TSBIE/BIEAP metadata) for explicit provenance review rather than auto-certifying
       or silently deleting curriculum history.
    """
    await sync_official_curriculum_registry(session)

    docs = (await session.execute(select(CurriculumDocument))).scalars().all()
    sources = {s.id: s for s in (await session.execute(select(CurriculumSource))).scalars().all()}
    topics = (await session.execute(select(Topic))).scalars().all()
    entries = (await session.execute(select(CurriculumEntry))).scalars().all()

    contamination_errors: List[Dict[str, Any]] = []
    flagged_legacy_records: List[Dict[str, Any]] = []
    verified_clean_documents: List[str] = []

    for doc in docs:
        leg_id = doc.legacy_source_id or ""
        src_obj = sources.get(leg_id) if leg_id else None
        src_board_text = (src_obj.board_or_state if src_obj else "").lower()
        url_low = (doc.official_url or "").lower()

        is_contaminated = False
        if doc.board_code == "ap_ssc" and (
            "telangana" in leg_id.lower()
            or "telangana" in src_board_text
            or "tsbie" in src_board_text
            or "scert.telangana.gov.in" in url_low
        ):
            is_contaminated = True
            contamination_errors.append(
                {
                    "document_id": doc.id,
                    "board_code": doc.board_code,
                    "issue": "ap_ssc_references_telangana_source_or_url",
                    "legacy_source_id": doc.legacy_source_id,
                    "official_url": doc.official_url,
                }
            )
        elif doc.board_code == "ap_intermediate" and (
            "tgbie" in leg_id.lower()
            or "tsbie" in leg_id.lower()
            or "tsbie / bieap" in src_board_text
            or "tgbie.cgg.gov.in" in url_low
        ):
            is_contaminated = True
            contamination_errors.append(
                {
                    "document_id": doc.id,
                    "board_code": doc.board_code,
                    "issue": "ap_intermediate_references_telangana_or_combined_source",
                    "legacy_source_id": doc.legacy_source_id,
                    "official_url": doc.official_url,
                }
            )
        elif doc.board_code in ("ts_ssc", "ts_intermediate") and (
            "cse.ap.gov.in" in url_low
            or "bieap.apcfss.in" in url_low
            or "ap_scert" in leg_id.lower()
            or "scert_ap" in leg_id.lower()
            or "bieap" in leg_id.lower()
            or "andhra pradesh" in src_board_text
        ):
            is_contaminated = True
            contamination_errors.append(
                {
                    "document_id": doc.id,
                    "board_code": doc.board_code,
                    "issue": "telangana_board_references_andhra_pradesh_source_or_url",
                    "legacy_source_id": doc.legacy_source_id,
                    "official_url": doc.official_url,
                }
            )

        if not is_contaminated and doc.verification_status == "verified_official":
            verified_clean_documents.append(doc.id)

    for src_id, src in sources.items():
        if src_id == "src_telugu_akademi_inter_2024":
            flagged_legacy_records.append(
                {
                    "record_type": "curriculum_source",
                    "record_id": src.id,
                    "board_or_state": src.board_or_state,
                    "status": "requires_provenance_review",
                    "reason": "combined_ap_ts_source_needs_board_separation",
                    "auto_certified": False,
                }
            )

    topics_by_id = {t.id: t for t in topics}
    for t in topics:
        if t.source_id == "src_ncert_school_2024" and t.translation_source_id == "src_scert_telangana_2024":
            flagged_legacy_records.append(
                {
                    "record_type": "legacy_topic",
                    "record_id": t.id,
                    "chapter_title": t.chapter_title,
                    "source_id": t.source_id,
                    "translation_source_id": t.translation_source_id,
                    "status": "requires_provenance_review",
                    "reason": "ncert_english_with_telangana_translation_stub_needs_state_specific_verification",
                    "auto_certified": False,
                }
            )

    for e in entries:
        if e.legacy_topic_id and e.legacy_topic_id in topics_by_id:
            lt = topics_by_id[e.legacy_topic_id]
            if (
                lt.source_id == "src_ncert_school_2024"
                and lt.translation_source_id == "src_scert_telangana_2024"
                and e.board_code == "ap_ssc"
            ):
                flagged_legacy_records.append(
                    {
                        "record_type": "curriculum_entry",
                        "record_id": e.id,
                        "board_code": e.board_code,
                        "legacy_topic_id": e.legacy_topic_id,
                        "status": "requires_provenance_review",
                        "reason": "ap_ssc_entry_links_legacy_ncert_telangana_stub",
                        "auto_certified": False,
                    }
                )

    return {
        "clean": len(contamination_errors) == 0,
        "contamination_errors": contamination_errors,
        "verified_clean_documents": verified_clean_documents,
        "flagged_legacy_records": flagged_legacy_records,
        "flagged_count": len(flagged_legacy_records),
    }
