import json
from typing import Dict, Any, List
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic, TopicAlias

# Authoritative target curriculum specification for Indian School (Classes 1-10) and Intermediate (MPC & BiPC)
TARGET_CURRICULUM_SPECS = [
    # School (Classes 1-10)
    {"education_level": "school", "grade_or_year": 1, "group_stream": None, "subject": "Mathematics"},
    {"education_level": "school", "grade_or_year": 1, "group_stream": None, "subject": "English"},
    {"education_level": "school", "grade_or_year": 2, "group_stream": None, "subject": "Mathematics"},
    {"education_level": "school", "grade_or_year": 2, "group_stream": None, "subject": "English"},
    {"education_level": "school", "grade_or_year": 3, "group_stream": None, "subject": "Mathematics"},
    {"education_level": "school", "grade_or_year": 3, "group_stream": None, "subject": "Science"},
    {"education_level": "school", "grade_or_year": 4, "group_stream": None, "subject": "Mathematics"},
    {"education_level": "school", "grade_or_year": 4, "group_stream": None, "subject": "Science"},
    {"education_level": "school", "grade_or_year": 5, "group_stream": None, "subject": "Mathematics"},
    {"education_level": "school", "grade_or_year": 5, "group_stream": None, "subject": "Science"},
    {"education_level": "school", "grade_or_year": 6, "group_stream": None, "subject": "Mathematics"},
    {"education_level": "school", "grade_or_year": 6, "group_stream": None, "subject": "Science"},
    {"education_level": "school", "grade_or_year": 6, "group_stream": None, "subject": "Social Studies"},
    {"education_level": "school", "grade_or_year": 7, "group_stream": None, "subject": "Mathematics"},
    {"education_level": "school", "grade_or_year": 7, "group_stream": None, "subject": "Science"},
    {"education_level": "school", "grade_or_year": 7, "group_stream": None, "subject": "Social Studies"},
    {"education_level": "school", "grade_or_year": 8, "group_stream": None, "subject": "Mathematics"},
    {"education_level": "school", "grade_or_year": 8, "group_stream": None, "subject": "Science"},
    {"education_level": "school", "grade_or_year": 8, "group_stream": None, "subject": "Social Studies"},
    {"education_level": "school", "grade_or_year": 9, "group_stream": None, "subject": "Mathematics"},
    {"education_level": "school", "grade_or_year": 9, "group_stream": None, "subject": "Science"},
    {"education_level": "school", "grade_or_year": 9, "group_stream": None, "subject": "Social Studies"},
    {"education_level": "school", "grade_or_year": 10, "group_stream": None, "subject": "Mathematics"},
    {"education_level": "school", "grade_or_year": 10, "group_stream": None, "subject": "Science"},
    {"education_level": "school", "grade_or_year": 10, "group_stream": None, "subject": "Social Studies"},
    # Intermediate 1st Year (MPC)
    {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "MPC", "subject": "Mathematics"},
    {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "MPC", "subject": "Physics"},
    {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "MPC", "subject": "Chemistry"},
    # Intermediate 1st Year (BiPC)
    {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "BiPC", "subject": "Botany"},
    {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "BiPC", "subject": "Zoology"},
    {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "BiPC", "subject": "Physics"},
    {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "BiPC", "subject": "Chemistry"},
    # Intermediate 2nd Year (MPC)
    {"education_level": "intermediate", "grade_or_year": 2, "group_stream": "MPC", "subject": "Mathematics"},
    {"education_level": "intermediate", "grade_or_year": 2, "group_stream": "MPC", "subject": "Physics"},
    {"education_level": "intermediate", "grade_or_year": 2, "group_stream": "MPC", "subject": "Chemistry"},
    # Intermediate 2nd Year (BiPC)
    {"education_level": "intermediate", "grade_or_year": 2, "group_stream": "BiPC", "subject": "Botany"},
    {"education_level": "intermediate", "grade_or_year": 2, "group_stream": "BiPC", "subject": "Zoology"},
    {"education_level": "intermediate", "grade_or_year": 2, "group_stream": "BiPC", "subject": "Physics"},
    {"education_level": "intermediate", "grade_or_year": 2, "group_stream": "BiPC", "subject": "Chemistry"},
]

async def generate_curriculum_coverage_report(session: AsyncSession) -> Dict[str, Any]:
    """
    Generate an authoritative curriculum coverage and readiness report.
    Inspects actual database records and measures completeness against target educational tiers.
    """
    # 1. Fetch all subjects with topics, sources, and aliases
    stmt = (
        select(Topic)
        .options(
            selectinload(Topic.subject),
            selectinload(Topic.source),
            selectinload(Topic.aliases),
        )
    )
    res = await session.execute(stmt)
    topics: List[Topic] = list(res.scalars().all())

    # Group topics by (education_level, grade_or_year, group_stream, subject_name)
    grouped: Dict[tuple, List[Topic]] = {}
    for t in topics:
        subj = t.subject
        key = (
            subj.education_level if subj else "unknown",
            t.grade_or_year,
            subj.group_stream if subj else None,
            subj.name if subj else "Unknown",
        )
        grouped.setdefault(key, []).append(t)

    # 2. Compile metrics for seeded topics
    seeded_matrix = []
    covered_keys = set()

    for key, topic_list in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1], str(x[0][2]), x[0][3])):
        edu_level, grade, stream, subj_name = key
        covered_keys.add((edu_level, grade, stream, subj_name))

        count_total = len(topic_list)
        count_en_title = sum(1 for t in topic_list if t.chapter_title)
        count_te_title = sum(1 for t in topic_list if getattr(t, "chapter_title_telugu", None))
        count_concept_sum = sum(1 for t in topic_list if getattr(t, "concept_summary_json", None))
        count_formulas = sum(1 for t in topic_list if t.verified_formulas_json)
        count_objectives = sum(1 for t in topic_list if t.learning_objectives_json)
        count_source = sum(1 for t in topic_list if t.source_id and t.source)
        total_aliases = sum(len(t.aliases) for t in topic_list if t.aliases)

        seeded_matrix.append({
            "education_level": edu_level,
            "grade_or_year": grade,
            "group_stream": stream,
            "subject": subj_name,
            "topic_count": count_total,
            "english_titles": count_en_title,
            "telugu_titles": count_te_title,
            "concept_summaries": count_concept_sum,
            "verified_formulas": count_formulas,
            "learning_objectives": count_objectives,
            "source_provenance": count_source,
            "total_aliases": total_aliases,
            "status": "VERIFIED_RECORDS",
        })

    # 3. Identify pending / unpopulated curriculum coverage
    pending_matrix = []
    for target in TARGET_CURRICULUM_SPECS:
        t_key = (target["education_level"], target["grade_or_year"], target["group_stream"], target["subject"])
        if t_key not in covered_keys:
            pending_matrix.append({
                "education_level": target["education_level"],
                "grade_or_year": target["grade_or_year"],
                "group_stream": target["group_stream"],
                "subject": target["subject"],
                "topic_count": 0,
                "status": "PENDING_CURRICULUM_CONTENT",
            })

    # 4. Total aggregate counts
    total_sources = (await session.execute(select(func.count(CurriculumSource.id)))).scalar_one()
    total_subjects = (await session.execute(select(func.count(Subject.id)))).scalar_one()
    total_topics_count = len(topics)
    total_alias_count = (await session.execute(select(func.count(TopicAlias.id)))).scalar_one()

    return {
        "summary": {
            "total_sources": total_sources,
            "total_subjects": total_subjects,
            "total_topics": total_topics_count,
            "total_aliases": total_alias_count,
            "seeded_subject_nodes": len(seeded_matrix),
            "pending_subject_nodes": len(pending_matrix),
        },
        "verified_coverage": seeded_matrix,
        "pending_coverage": pending_matrix,
    }


def format_coverage_table(report: Dict[str, Any]) -> str:
    """Format the curriculum coverage report into a clear Markdown table."""
    lines = []
    lines.append("# Curriculum Coverage Matrix (Classes 1-10 & Intermediate MPC/BiPC)\n")

    summ = report["summary"]
    lines.append(f"**Total Verified Sources:** {summ['total_sources']} | "
                 f"**Total Subjects:** {summ['total_subjects']} | "
                 f"**Total Seeded Topics:** {summ['total_topics']} | "
                 f"**Total Multilingual Aliases:** {summ['total_aliases']}\n")
    lines.append(f"**Seeded Subject Nodes:** {summ['seeded_subject_nodes']} | "
                 f"**Pending Curriculum Nodes:** {summ['pending_subject_nodes']}\n")

    lines.append("## Verified Curriculum Records\n")
    lines.append("| Tier | Grade/Year | Stream | Subject | Topics | English | Telugu | Concept Summary | Formulas | Objectives | Sources | Aliases | Status |")
    lines.append("| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for r in report["verified_coverage"]:
        stream_str = r["group_stream"] or "—"
        lines.append(
            f"| {r['education_level'].capitalize()} | {r['grade_or_year']} | {stream_str} | {r['subject']} | "
            f"{r['topic_count']} | {r['english_titles']} | {r['telugu_titles']} | {r['concept_summaries']} | "
            f"{r['verified_formulas']} | {r['learning_objectives']} | {r['source_provenance']} | "
            f"{r['total_aliases']} | ✅ VERIFIED |"
        )

    lines.append("\n## Pending Curriculum Coverage (Unpopulated Core Nodes)\n")
    lines.append("| Tier | Grade/Year | Stream | Subject | Topics | Status |")
    lines.append("| :--- | :---: | :---: | :--- | :---: | :--- |")
    for p in report["pending_coverage"]:
        stream_str = p["group_stream"] or "—"
        lines.append(
            f"| {p['education_level'].capitalize()} | {p['grade_or_year']} | {stream_str} | {p['subject']} | "
            f"0 | ⏳ PENDING CURRICULUM CONTENT |"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    import asyncio
    from backend.app.db.session import async_session_maker

    async def main():
        async with async_session_maker() as session:
            report = await generate_curriculum_coverage_report(session)
            print(format_coverage_table(report))

    asyncio.run(main())
