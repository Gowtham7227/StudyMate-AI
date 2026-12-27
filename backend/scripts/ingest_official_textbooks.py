"""
Controlled Official Textbook Discovery & Ingestion CLI (Phase AA).

Safely discovers and ingests official public AP SCERT / TS SCERT / BIEAP / TGBIE
textbooks into an explicit target database up to `awaiting_verification` (never
auto-promoting to `verified_official` without explicit human verification and never
operating against an unconfigured default production/local database without opt-in).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.db.migrations.runner import run_migrations
from backend.app.services.curriculum_ingestion_service import (
    MAX_DOCUMENT_BYTES,
    CurriculumIngestionOrchestrator,
    default_official_pdf_stream_fetcher,
)
from backend.app.services.curriculum_intelligence_service import CURRENT_ACADEMIC_YEAR
from backend.app.services.textbook_knowledge_service import OfficialTextbookCatalog

PROTECTED_DEFAULT_DB = Path("backend/tutor_app.db").resolve()


async def fetch_official_url_bytes(url: str, *, timeout_sec: int = 90) -> Tuple[bytes, Optional[str]]:
    def _blocking() -> Tuple[bytes, Optional[str]]:
        req = urllib.request.Request(url, headers={"User-Agent": "StudyMate-AI-Curriculum-Ingestion/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            c_len = resp.headers.get("Content-Length")
            if c_len and int(c_len) > MAX_DOCUMENT_BYTES:
                raise ValueError(
                    f"Remote document exceeds {MAX_DOCUMENT_BYTES // (1024 * 1024)} MB safety limit "
                    f"({int(c_len) / 1048576:.2f} MB)."
                )
            data = resp.read(MAX_DOCUMENT_BYTES + 1)
            if len(data) > MAX_DOCUMENT_BYTES:
                raise ValueError(f"Downloaded payload exceeds {MAX_DOCUMENT_BYTES // (1024 * 1024)} MB safety limit.")
            return data, resp.headers.get("Content-Type")

    return await asyncio.to_thread(_blocking)


async def run_controlled_ingestion(
    *,
    database_url: str,
    state_code: Optional[str] = None,
    board_code: Optional[str] = None,
    class_or_year: Optional[int] = None,
    limit: int = 4,
    dry_run: bool = False,
    stream_large: bool = False,
) -> Dict[str, Any]:
    if "tutor_app.db" in database_url and not os.getenv("ALLOW_TARGET_TUTOR_DB"):
        raise RuntimeError(
            "Safety guard: refusing to ingest into tutor_app.db without explicit isolated DB or override."
        )

    manifest = OfficialTextbookCatalog.list_manifest(
        state_code=state_code,
        board_code=board_code,
        class_or_year=class_or_year,
        downloadable_only=not stream_large,
    )[: max(1, limit)]

    if dry_run:
        return {"dry_run": True, "selected_count": len(manifest), "manifest": manifest, "results": []}

    engine = create_async_engine(database_url, poolclass=NullPool)
    await run_migrations(target_engine=engine)
    sm = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    results: List[Dict[str, Any]] = []
    try:
        async with sm() as session:
            for item in manifest:
                try:
                    if stream_large and not item.get("within_ingestion_limit"):
                        res = await CurriculumIngestionOrchestrator.ingest_large_document_streamed(
                            session,
                            board_code=item["board_code"],
                            academic_year=CURRENT_ACADEMIC_YEAR,
                            class_or_year=item["class_or_year"],
                            subject_name=item["subject_name"],
                            document_title=item["document_title"],
                            source_url=item["official_url"],
                            medium=item["medium"],
                            stream_fetcher=default_official_pdf_stream_fetcher,
                        )
                    else:
                        res = await CurriculumIngestionOrchestrator.ingest_document(
                            session,
                            board_code=item["board_code"],
                            academic_year=CURRENT_ACADEMIC_YEAR,
                            class_or_year=item["class_or_year"],
                            subject_name=item["subject_name"],
                            document_title=item["document_title"],
                            source_url=item["official_url"],
                            medium=item["medium"],
                            fetcher=fetch_official_url_bytes,
                        )
                    await session.commit()
                    results.append({"title": item["document_title"], **res})
                except Exception as exc:
                    await session.rollback()
                    results.append({"title": item["document_title"], "error": str(exc)})
    finally:
        await engine.dispose()

    return {"dry_run": False, "selected_count": len(manifest), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="StudyMate AI Phase AA Official Textbook Ingestion")
    parser.add_argument("--database-url", required=True, help="Target SQLAlchemy async DB URL")
    parser.add_argument("--state", default=None, help="Filter state: andhra_pradesh or telangana")
    parser.add_argument("--board", default=None, help="Filter board_code e.g. ap_ssc or ts_ssc")
    parser.add_argument("--class-num", type=int, default=None, help="Filter class/year e.g. 9 or 10")
    parser.add_argument("--limit", type=int, default=3, help="Max downloadable books per batch")
    parser.add_argument("--dry-run", action="store_true", help="Report matching manifest without downloading")
    parser.add_argument("--stream-large", action="store_true", help="Enable bounded streaming for >25 MB PDFs")
    args = parser.parse_args()

    out = asyncio.run(
        run_controlled_ingestion(
            database_url=args.database_url,
            state_code=args.state,
            board_code=args.board,
            class_or_year=args.class_num,
            limit=args.limit,
            dry_run=args.dry_run,
            stream_large=args.stream_large,
        )
    )
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
