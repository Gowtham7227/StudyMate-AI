"""
Phase Q — Controlled, Auditable Official Curriculum Ingestion & Verification Engine.

Modular components:
1. OfficialSourceDiscovery
2. CurriculumDocumentDownloader
3. DocumentFormatDetector
4. OCRAdapter (pluggable & isolated)
5. PDFTextExtractor
6. CurriculumStructureParser
7. CurriculumValidationService
8. CurriculumVersionDiffService
9. CurriculumIngestionOrchestrator

Non-negotiable integrity rules:
- Never mark third-party URLs or uncertain extractions as `verified_official`.
- Never auto-promote a document solely because its PDF downloaded or parsed.
- Never fabricate missing official outcomes, exam marks, weights, or blueprints.
- Preserve exact source-page references on every extracted unit, chapter, and topic.
- Preserve historical curriculum records and Phase P student progress on version updates.
"""

from __future__ import annotations

import asyncio
import hashlib
import html as html_lib
import json
import os
import re
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple
from urllib.parse import urljoin, urlparse

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.curriculum_registry import (
    CurriculumDocument,
    CurriculumEntry,
    CurriculumIngestionRecord,
    CurriculumVersionDiff,
    TextbookPassage,
)
from backend.app.services.curriculum_intelligence_service import (
    BOARD_REGISTRY,
    CURRENT_ACADEMIC_YEAR,
    OFFICIAL_PORTALS,
    derive_board_pathway,
    format_class_label,
    sync_official_curriculum_registry,
)
from backend.app.services.observability import redact_sensitive_text

MAX_DOCUMENT_BYTES = 25 * 1024 * 1024  # 25 MB safety bound

OFFICIAL_ALLOWED_HOSTS: Dict[str, Tuple[str, ...]] = {
    "ap_ssc": ("cse.ap.gov.in", "scert.ap.gov.in"),
    "ts_ssc": ("scert.telangana.gov.in",),
    "cbse": ("cbseacademic.nic.in", "cbse.gov.in", "ncert.nic.in"),
    "cisce": ("cisce.ac", "www.cisce.org", "cisce.org"),
    "ap_intermediate": ("bieap.apcfss.in", "bie.ap.gov.in"),
    "ts_intermediate": ("tgbie.cgg.gov.in", "tsbie.cgg.gov.in"),
}

_SENSITIVE_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/(?:home|Users|var|etc|tmp)/)[^\s,;\"']+")


def _sanitize_error_msg(raw: Any) -> str:
    txt = redact_sensitive_text(str(raw or ""))
    txt = _SENSITIVE_PATH_RE.sub("<redacted-path>", txt)
    return " ".join(txt.split())[:380]


# ============================================================================
# 1. OfficialSourceDiscovery
# ============================================================================


@dataclass(frozen=True)
class DiscoveredSource:
    board_code: str
    board_name: str
    jurisdiction: str
    academic_year: str
    class_or_year: int
    class_or_year_label: str
    pathway: str
    stream_code: Optional[str]
    subject_name: str
    medium: str
    document_title: str
    official_url: str
    publication_date: Optional[str] = None
    is_official_domain: bool = False
    document_format: str = "portal_index"
    discovery_timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    availability: str = "portal_declared"
    extraction_readiness: str = "awaiting_pdf_discovery"


class OfficialSourceDiscovery:
    """
    Discovers candidate official curriculum documents exclusively from allowlisted
    Indian board portals without making unguarded external calls during offline CI.
    """

    @staticmethod
    def is_official_portal_url(board_code: str, url: str) -> bool:
        try:
            parsed = urlparse((url or "").strip())
        except Exception:
            return False
        if parsed.scheme not in ("https", "http"):
            return False
        host = (parsed.hostname or "").strip().lower()
        if not host:
            return False
        allowed = OFFICIAL_ALLOWED_HOSTS.get(str(board_code or "").strip().lower(), ())
        return any(host == dom or host.endswith(f".{dom}") for dom in allowed)

    @classmethod
    def discover_portal_catalog(
        cls,
        *,
        board_code: Optional[str] = None,
        academic_year: str = CURRENT_ACADEMIC_YEAR,
    ) -> List[DiscoveredSource]:
        """Generate structured discovery entries covering boards, classes, streams, and subjects."""
        items: List[DiscoveredSource] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        target_boards = (
            [board_code] if (board_code and board_code in BOARD_REGISTRY) else list(BOARD_REGISTRY.keys())
        )
        for b_code in target_boards:
            meta = BOARD_REGISTRY[b_code]
            portal_url = meta["official_url"]
            is_off = cls.is_official_portal_url(b_code, portal_url)
            is_ts_pending = b_code in ("ts_ssc", "ts_intermediate")
            for cls_num in meta["classes"]:
                pw, _pw_lbl = derive_board_pathway(b_code, cls_num)
                cls_lbl = format_class_label(b_code, cls_num)
                streams = (meta.get("streams_by_grade") or {}).get(cls_num) or [None]
                for st in streams:
                    subjs = _subjects_for_band_helper(b_code, cls_num, st)
                    for med in meta["mediums"][:1]:
                        items.append(
                            DiscoveredSource(
                                board_code=b_code,
                                board_name=meta["board_name"],
                                jurisdiction=meta["jurisdiction"],
                                academic_year=academic_year,
                                class_or_year=cls_num,
                                class_or_year_label=cls_lbl,
                                pathway=pw,
                                stream_code=st,
                                subject_name=", ".join(subjs[:3]) + ("..." if len(subjs) > 3 else ""),
                                medium=med,
                                document_title=f"{meta['board_name']} {cls_lbl}" + (f" ({st})" if st else "") + f" Curriculum ({academic_year})",
                                official_url=portal_url,
                                is_official_domain=is_off,
                                document_format="html_portal_index",
                                discovery_timestamp=now_iso,
                                availability="portal_reachable_pending_pdf_crawl" if is_ts_pending else "portal_declared",
                                extraction_readiness=(
                                    "awaiting_official_pdf_ingestion" if is_ts_pending else "ready_for_portal_fetch"
                                ),
                            )
                        )
        return items

    @classmethod
    def discover_telangana_scert_dry_run(
        cls,
        *,
        portal_html: Optional[str] = None,
        academic_year: str = CURRENT_ACADEMIC_YEAR,
    ) -> Dict[str, Any]:
        """
        Phase Z4 — Dry-run discovery for Telangana SCERT (`ts_ssc`, Classes 1-10) without
        downloading, storing, or ingesting textbook PDFs or auto-promoting verification status.
        Parses real observed portal HTML links when supplied; never fabricates chapter URLs.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        portal_url = OFFICIAL_PORTALS["ts_ssc"]
        assert cls.is_official_portal_url("ts_ssc", portal_url)

        observed_links: List[Dict[str, str]] = []
        if portal_html:
            for m in re.finditer(
                r"""<a[^>]+href=["']([^"']+)["'][^>]*>(.*?)</a>""",
                portal_html,
                flags=re.IGNORECASE | re.DOTALL,
            ):
                href = m.group(1).strip()
                txt = re.sub(r"<[^>]+>", " ", m.group(2))
                txt = " ".join(txt.split())[:120]
                if not href or href.startswith("#") or href.lower().startswith("javascript:"):
                    continue
                low_href = href.lower()
                if any(tok in low_href for tok in ("academic", "calendar", "fln", "worksheet", "displaycontent", "ebook", "textbook", "syllabus")):
                    fmt = "pdf" if low_href.endswith(".pdf") else "html_asp_portal"
                    observed_links.append(
                        {
                            "href": href,
                            "link_text": txt or "(portal navigation link)",
                            "document_format": fmt,
                        }
                    )

        ts_meta = BOARD_REGISTRY["ts_ssc"]
        entries: List[Dict[str, Any]] = []
        for cls_num in ts_meta["classes"]:
            cls_lbl = format_class_label("ts_ssc", cls_num)
            subjs = _subjects_for_band_helper("ts_ssc", cls_num, None)
            for subj in subjs:
                meds = ["te-IN"] if subj == "Telugu" else (["en-IN"] if subj == "English" else ["te-IN", "en-IN"])
                for med in meds:
                    entries.append(
                        {
                            "board_code": "ts_ssc",
                            "official_url": portal_url,
                            "class_or_year": cls_num,
                            "class_label": cls_lbl,
                            "subject": subj,
                            "medium": med,
                            "academic_year": academic_year,
                            "document_format": "html_portal_index",
                            "discovery_timestamp": now_iso,
                            "source_title": f"SCERT Telangana {cls_lbl} {subj} ({med}) — Portal Index Discovery",
                            "availability": "portal_listed_awaiting_textbook_crawl",
                            "extraction_readiness": "dry_run_only_awaiting_pdf_acquisition",
                            "verification_status": "pending_verification",
                            "pdf_downloaded": False,
                            "ingested": False,
                        }
                    )

        return {
            "board_code": "ts_ssc",
            "portal_url": portal_url,
            "is_official_domain": cls.is_official_portal_url("ts_ssc", portal_url),
            "dry_run": True,
            "pdf_downloaded": False,
            "ingested": False,
            "auto_promoted": False,
            "discovery_timestamp": now_iso,
            "total_class_subject_medium_slots": len(entries),
            "observed_portal_links": observed_links,
            "catalog_entries": entries,
        }

    # ========================================================================
    # Phase AC5 — Telangana SCERT Safe WebForms / Referer Catalog Discovery
    # ========================================================================

    TS_SCERT_HOME_URL = "https://scert.telangana.gov.in/"
    TS_SCERT_EBOOKS_URL = "https://scert.telangana.gov.in/DisplayContent.aspx?encry=ammkNW4/gx+NeApstGPX+A=="
    TS_SCERT_SYLLABUS_URL = "https://scert.telangana.gov.in/DisplayContent.aspx?encry=Z+4YBPX+caUE5uiQSu6xdg=="

    @staticmethod
    def parse_asp_net_webforms_state(raw_html: str) -> Dict[str, Any]:
        """Extract ViewState fields and __doPostBack targets cleanly from ASP.NET WebForms HTML."""
        unesc = html_lib.unescape(raw_html or "")
        form_m = re.search(r'<form[^>]+action=["\']([^"\']*)["\']', unesc, re.IGNORECASE)
        hidden_fields: Dict[str, str] = {}
        for name in ("__VIEWSTATE", "__VIEWSTATEGENERATOR", "__EVENTVALIDATION"):
            m_val = re.search(
                rf'name=["\']{re.escape(name)}["\'][^>]*value=["\']([^"\']*)["\']',
                unesc,
                re.IGNORECASE,
            )
            if m_val:
                hidden_fields[name] = m_val.group(1)

        postbacks: List[Dict[str, str]] = []
        seen_pb: set[Tuple[str, str]] = set()
        for m in re.finditer(
            r"""__doPostBack\(\s*['"]([^'"]+)['"]\s*,\s*['"]([^'"]*)['"]\s*\)[^>]*>(.*?)</a>""",
            unesc,
            re.IGNORECASE | re.DOTALL,
        ):
            tgt, arg = m.group(1).strip(), m.group(2).strip()
            lbl = " ".join(re.sub(r"<[^>]+>", " ", m.group(3)).split())[:120]
            if (tgt, arg) not in seen_pb:
                seen_pb.add((tgt, arg))
                postbacks.append({"event_target": tgt, "event_argument": arg, "label": lbl})
        return {
            "form_action": form_m.group(1).strip() if form_m else None,
            "hidden_fields": hidden_fields,
            "has_viewstate": "__VIEWSTATE" in hidden_fields,
            "postback_controls": postbacks,
        }

    @classmethod
    def parse_ts_scert_ebooks_html(
        cls,
        raw_html: str,
        *,
        base_url: str = TS_SCERT_HOME_URL,
    ) -> List[Dict[str, Any]]:
        """
        Parse Telangana SCERT E-Books table HTML into structured catalog metadata.
        Separates direct `scert.telangana.gov.in` PDFs from external `drive.google.com` mirrors.
        """
        unesc = html_lib.unescape(raw_html or "")
        # Focus on ContentPlaceHolder1 body when present to skip navigation menus
        idx = unesc.find("ContentPlaceHolder1")
        body = unesc[idx:] if idx != -1 else unesc
        end_idx = body.find("<footer")
        if end_idx != -1:
            body = body[:end_idx]

        anchors = re.findall(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', body, re.IGNORECASE | re.DOTALL)
        out: List[Dict[str, Any]] = []
        seen_urls: set[str] = set()
        for raw_href, raw_label in anchors:
            href_norm = " ".join(raw_href.strip().replace("\\", "/").lstrip("./").split())
            label = " ".join(re.sub(r"<[^>]+>", " ", raw_label).split())
            if not href_norm or href_norm.startswith(("#", "javascript:")):
                continue
            low_all = f"{href_norm} {label}".lower()
            if "displaycontent.aspx" in low_all or "home.aspx" in low_all or href_norm.endswith(".rar"):
                continue
            if not (".pdf" in href_norm.lower() or "drive.google.com" in href_norm.lower()):
                continue

            if href_norm.startswith("http"):
                full_url = href_norm
            else:
                full_url = urljoin(base_url, urllib.parse.quote(href_norm, safe="/-_.~"))
            if full_url in seen_urls:
                continue
            seen_urls.add(full_url)

            # Infer class (1-10) honestly from SCERT naming conventions (e.g. x_, ix_, 10_, 9_)
            cls_num: Optional[int] = None
            for cand, patterns in (
                (10, (r"\b10(?:th|_|tm|em|um|hm|km|mm|tml)", r"\bx(?:th|_| )", r"xth\s+class")),
                (9, (r"\b9(?:th|_|tm|em|um|hm|km|mm|tml)", r"\bix(?:_| )", r"\b9\s+social")),
                (8, (r"\b8(?:th|_|tm|em|um|hm)", r"\bviii(?:_| )")),
                (7, (r"\b7(?:th|_|tm|em|um|hm)", r"\bvii(?:_| )")),
                (6, (r"\b6(?:th|_|tm|em|um|hm)", r"\bvi(?:_| )")),
            ):
                if any(re.search(pat, low_all) for pat in patterns):
                    cls_num = cand
                    break

            subj = "General"
            if any(k in low_all for k in ("_mat", "math")):
                subj = "Mathematics"
            elif any(k in low_all for k in ("_phy", "physics", "ps_")):
                subj = "Physical Science"
            elif any(k in low_all for k in ("_bio", "biology", "bs_")):
                subj = "Biological Science"
            elif any(k in low_all for k in ("_soc", "social", "ss_")):
                subj = "Social Studies"
            elif any(k in low_all for k in ("_tel", "telugu")):
                subj = "Telugu"
            elif any(k in low_all for k in ("_eng", "english")):
                subj = "English"
            elif any(k in low_all for k in ("_ee", "environ")):
                subj = "Environmental Education"
            elif any(k in low_all for k in ("_hin", "hindi")):
                subj = "Hindi"
            elif any(k in low_all for k in ("_san", "sanskrit")):
                subj = "Sanskrit"

            medium = "bilingual"
            if "em_" in low_all or " em " in low_all or "_em." in low_all or "english" in subj.lower():
                medium = "en-IN"
            elif "tm_" in low_all or " tm " in low_all or "_tm." in low_all or "_tel" in low_all or "telugu fl" in low_all:
                medium = "te-IN"
            elif "um_" in low_all or "urdu" in low_all:
                medium = "ur-IN"
            elif "hm_" in low_all or "hindi" in low_all:
                medium = "hi-IN"

            is_official = cls.is_official_portal_url("ts_ssc", full_url)
            out.append(
                {
                    "state_code": "telangana",
                    "board_code": "ts_ssc",
                    "class_or_year": cls_num,
                    "subject_name": subj,
                    "medium": medium,
                    "label": label[:120] or subj,
                    "official_url": full_url,
                    "is_official_domain": is_official,
                    "hosting_kind": "scert_direct_pdf" if is_official else "external_drive_mirror",
                    "availability": "discovered_direct_pdf" if is_official else "external_mirror_requires_host_review",
                }
            )
        return out

    @classmethod
    async def discover_ts_scert_catalog_with_session(
        cls,
        fetcher: Callable[..., Awaitable[Tuple[int, str, Dict[str, str], str]]],
        *,
        max_postbacks: int = 2,
    ) -> Dict[str, Any]:
        """
        Session-aware bounded Telangana SCERT catalog discovery:
        1. Opens SCERT Home (`scert.telangana.gov.in/`) to establish session cookies.
        2. Requests E-Books (`ammkNW4/gx+NeApstGPX+A==`) and Syllabus (`Z+4YBPX+caUE5uiQSu6xdg==`)
           with `Referer: https://scert.telangana.gov.in/` (required by SCERT ASP.NET to avoid
           redirecting back to Home.aspx).
        3. Parses WebForms ViewState / postback controls with strict request-budget cap (`max_postbacks`).
        """
        for target_u in (cls.TS_SCERT_HOME_URL, cls.TS_SCERT_EBOOKS_URL, cls.TS_SCERT_SYLLABUS_URL):
            if not cls.is_official_portal_url("ts_ssc", target_u):
                raise ValueError(f"Blocked non-official TS portal URL: {target_u}")

        home_status, home_final, _h_hdrs, home_html = await fetcher(cls.TS_SCERT_HOME_URL, headers={})
        ref_headers = {"Referer": home_final or cls.TS_SCERT_HOME_URL}
        ebk_status, ebk_final, _e_hdrs, ebk_html = await fetcher(cls.TS_SCERT_EBOOKS_URL, headers=ref_headers)
        syl_status, syl_final, _s_hdrs, syl_html = await fetcher(cls.TS_SCERT_SYLLABUS_URL, headers=ref_headers)

        ebooks_entries = cls.parse_ts_scert_ebooks_html(ebk_html, base_url=cls.TS_SCERT_HOME_URL)
        syllabus_entries = cls.parse_ts_scert_ebooks_html(syl_html, base_url=cls.TS_SCERT_HOME_URL)
        webforms_state = cls.parse_asp_net_webforms_state(home_html)

        direct_scert = [e for e in ebooks_entries if e["is_official_domain"]]
        external_mirrors = [e for e in ebooks_entries if not e["is_official_domain"]]
        postback_probes: List[Dict[str, Any]] = []
        cap = max(0, min(int(max_postbacks or 0), 5))
        if cap > 0 and webforms_state["has_viewstate"]:
            form_action = webforms_state["form_action"] or "Home.aspx"
            post_url = urljoin(cls.TS_SCERT_HOME_URL, form_action)
            if cls.is_official_portal_url("ts_ssc", post_url):
                for pb in webforms_state["postback_controls"][:cap]:
                    form_data = {
                        "__EVENTTARGET": pb["event_target"],
                        "__EVENTARGUMENT": pb["event_argument"],
                        **webforms_state["hidden_fields"],
                    }
                    try:
                        p_status, p_final, p_hdrs, _p_body = await fetcher(
                            post_url,
                            method="POST",
                            headers={**ref_headers, "Content-Type": "application/x-www-form-urlencoded"},
                            form_data=form_data,
                        )
                        postback_probes.append(
                            {
                                "event_target": pb["event_target"],
                                "label": pb["label"],
                                "status": p_status,
                                "resolved_url": p_final,
                                "content_type": p_hdrs.get("content-type") or p_hdrs.get("Content-Type"),
                                "is_official_domain": cls.is_official_portal_url("ts_ssc", p_final or ""),
                            }
                        )
                    except Exception as exc:
                        postback_probes.append(
                            {
                                "event_target": pb["event_target"],
                                "label": pb["label"],
                                "error": _sanitize_error_msg(exc),
                            }
                        )

        return {
            "board_code": "ts_ssc",
            "home_status": home_status,
            "ebooks_status": ebk_status,
            "ebooks_final_url": ebk_final,
            "syllabus_status": syl_status,
            "syllabus_final_url": syl_final,
            "total_ebooks_discovered": len(ebooks_entries),
            "direct_scert_pdf_count": len(direct_scert),
            "external_drive_mirror_count": len(external_mirrors),
            "syllabus_pdf_count": len(syllabus_entries),
            "webforms_viewstate_present": webforms_state["has_viewstate"],
            "postback_controls_detected": len(webforms_state["postback_controls"]),
            "postback_probes": postback_probes,
            "direct_scert_entries": direct_scert,
            "external_mirror_entries": external_mirrors,
            "syllabus_entries": syllabus_entries,
        }


def _subjects_for_band_helper(board_code: str, class_or_year: int, stream_code: Optional[str]) -> List[str]:
    from backend.app.services.curriculum_intelligence_service import get_subjects_for_board_class_stream

    return get_subjects_for_board_class_stream(board_code, class_or_year, stream_code)


# ============================================================================
# 2. DocumentFormatDetector
# ============================================================================


class DocumentFormatDetector:
    """Detect official document format reliably from raw bytes and URL/content-type hints."""

    @staticmethod
    def detect(content_bytes: bytes, *, content_type: Optional[str] = None, source_url: Optional[str] = None) -> str:
        if not content_bytes:
            return "unknown"
        head = content_bytes[:1024].lstrip()
        if head.startswith(b"%PDF-"):
            # Heuristic: check whether PDF contains embedded text operators or looks image-only
            if b"BT" not in content_bytes and (b"/Subtype /Image" in content_bytes or b"/Subtype/Image" in content_bytes):
                return "scanned_pdf"
            return "pdf"
        low_head = head[:256].lower()
        if low_head.startswith(b"<!doctype html") or low_head.startswith(b"<html") or (
            content_type and "html" in content_type.lower()
        ):
            return "html"
        # Check printable UTF-8 plain text (or Telugu Unicode UTF-8 text)
        try:
            decoded = content_bytes[:4096].decode("utf-8")
            printable_ratio = sum(1 for ch in decoded if ch.isprintable() or ch in "\r\n\t") / max(1, len(decoded))
            if printable_ratio >= 0.85:
                return "text"
        except UnicodeDecodeError:
            pass
        return "unknown"


# ============================================================================
# 3. CurriculumDocumentDownloader
# ============================================================================


AsyncBytesFetcher = Callable[[str], Awaitable[Tuple[bytes, Optional[str]]]]


@dataclass(frozen=True)
class DownloadResult:
    ok: bool
    content_bytes: bytes = b""
    checksum_sha256: Optional[str] = None
    content_type: Optional[str] = None
    retrieved_at: Optional[datetime] = None
    duplicate_document_id: Optional[str] = None
    error: Optional[str] = None


class CurriculumDocumentDownloader:
    """
    Retrieves curriculum document bytes cleanly (via injected fetcher or direct bytes),
    computes SHA-256 checksums, enforces size limits, and checks duplicate checksums.
    """

    @staticmethod
    async def retrieve_and_fingerprint(
        session: AsyncSession,
        *,
        board_code: str,
        academic_year: str,
        source_url: str,
        raw_bytes: Optional[bytes] = None,
        content_type: Optional[str] = None,
        fetcher: Optional[AsyncBytesFetcher] = None,
        now: Optional[datetime] = None,
    ) -> DownloadResult:
        ref_now = now or datetime.now(timezone.utc)
        payload = raw_bytes
        c_type = content_type

        if payload is None:
            if fetcher is None:
                return DownloadResult(
                    ok=False,
                    error="Offline mode: no document payload or authorized fetcher provided.",
                )
            try:
                payload, fetched_ct = await fetcher(source_url)
                c_type = c_type or fetched_ct
            except Exception as exc:
                return DownloadResult(ok=False, error=f"Download failed: {_sanitize_error_msg(exc)}")

        if not isinstance(payload, (bytes, bytearray)) or len(payload) == 0:
            return DownloadResult(ok=False, error="Downloaded document is empty.")
        raw = bytes(payload)
        if len(raw) > MAX_DOCUMENT_BYTES:
            return DownloadResult(ok=False, error="Document exceeds maximum allowed 25MB limit.")

        checksum = hashlib.sha256(raw).hexdigest()
        dup_row = (
            await session.execute(
                select(CurriculumIngestionRecord)
                .where(
                    CurriculumIngestionRecord.board_code == board_code,
                    CurriculumIngestionRecord.academic_year == academic_year,
                    CurriculumIngestionRecord.checksum_sha256 == checksum,
                    CurriculumIngestionRecord.ingestion_status != "rejected",
                )
                .limit(1)
            )
        ).scalar_one_or_none()

        return DownloadResult(
            ok=True,
            content_bytes=raw,
            checksum_sha256=checksum,
            content_type=c_type,
            retrieved_at=ref_now,
            duplicate_document_id=dup_row.document_id if dup_row else None,
        )


# ============================================================================
# 3b. Phase AC4 — Bounded Streaming Downloader & Resume State (>25 MB PDFs)
# ============================================================================

LARGE_PDF_MAX_BYTES = 200 * 1024 * 1024  # Hard cumulative ceiling (never unbounded)


@dataclass(frozen=True)
class LargePDFStreamConfig:
    """Explicit safety envelope for >25 MB official PDF ingestion without raising global MAX_DOCUMENT_BYTES."""

    max_total_bytes: int = LARGE_PDF_MAX_BYTES
    chunk_size_bytes: int = 256 * 1024
    per_chunk_timeout_sec: float = 20.0
    max_total_duration_sec: float = 300.0
    stream_batch_count: int = 40
    max_batches: int = 120


@dataclass
class StreamDownloadState:
    source_url: str
    part_file_path: str
    bytes_downloaded: int = 0
    expected_total_bytes: Optional[int] = None
    partial_sha256: Optional[str] = None
    completed: bool = False
    resumed_from_offset: int = 0
    supports_range_resume: bool = False
    content_type: Optional[str] = None
    error: Optional[str] = None


# Signature: (url, start_offset, chunk_size, timeout_sec) -> (status_code, headers_lower_dict, chunk_iterable)
AsyncStreamChunkFetcher = Callable[
    [str, int, int, float],
    Awaitable[Tuple[int, Dict[str, str], Iterable[bytes]]],
]


async def default_official_pdf_stream_fetcher(
    url: str,
    start_offset: int = 0,
    chunk_size: int = 256 * 1024,
    timeout_sec: float = 20.0,
) -> Tuple[int, Dict[str, str], Any]:
    """
    True O(chunk_size) memory-bounded stdlib HTTP stream fetcher supporting Range resume
    and per-chunk timeouts without buffering the entire PDF in RAM.
    """

    def _open():
        hdrs = {"User-Agent": "StudyMate-AI-Curriculum-StreamIngestion/1.0"}
        if start_offset > 0:
            hdrs["Range"] = f"bytes={start_offset}-"
        req = urllib.request.Request(url, headers=hdrs)
        resp = urllib.request.urlopen(req, timeout=timeout_sec)
        status = int(getattr(resp, "status", 200))
        resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return resp, status, resp_hdrs

    resp, status, resp_hdrs = await asyncio.to_thread(_open)

    async def _chunk_gen():
        read_total = 0
        try:
            while True:
                blk = await asyncio.wait_for(
                    asyncio.to_thread(resp.read, chunk_size),
                    timeout=timeout_sec,
                )
                if not blk:
                    break
                yield blk
                read_total += len(blk)
                if start_offset + read_total > LARGE_PDF_MAX_BYTES:
                    break
        finally:
            try:
                await asyncio.to_thread(resp.close)
            except Exception:
                pass

    return status, resp_hdrs, _chunk_gen()


def _compute_file_sha256(file_path: str, chunk_size: int = 256 * 1024) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class BoundedStreamingPDFDownloader:
    """
    Streams official >25 MB PDFs directly to a temporary `.part` file in bounded chunks
    with strict size caps, timeout enforcement, early magic-header validation,
    interrupted-download checkpointing, HTTP Range resume recovery, and SHA-256 verification.
    """

    @staticmethod
    async def stream_to_tempfile(
        session: AsyncSession,
        *,
        board_code: str,
        academic_year: str,
        source_url: str,
        stream_fetcher: AsyncStreamChunkFetcher,
        work_dir: Optional[str] = None,
        resume_state: Optional[StreamDownloadState] = None,
        config: Optional[LargePDFStreamConfig] = None,
        now: Optional[datetime] = None,
    ) -> Tuple[DownloadResult, StreamDownloadState]:
        cfg = config or LargePDFStreamConfig()
        ref_now = now or datetime.now(timezone.utc)
        if cfg.max_total_bytes <= 0 or cfg.max_total_bytes > LARGE_PDF_MAX_BYTES:
            raise ValueError(f"max_total_bytes must be within 1..{LARGE_PDF_MAX_BYTES}.")

        if not OfficialSourceDiscovery.is_official_portal_url(board_code, source_url):
            dummy_state = StreamDownloadState(
                source_url=source_url,
                part_file_path=resume_state.part_file_path if resume_state else "",
                error="unverified_non_official_source_domain",
            )
            return DownloadResult(ok=False, error="Source URL is not on the official board allowlist."), dummy_state

        os.makedirs(work_dir or tempfile.gettempdir(), exist_ok=True)
        part_path = (
            resume_state.part_file_path
            if resume_state and resume_state.part_file_path
            else os.path.join(work_dir or tempfile.gettempdir(), f"studymate_pdf_{uuid.uuid4().hex[:12]}.part")
        )
        prior_bytes = 0
        if resume_state and not resume_state.completed and os.path.exists(part_path):
            prior_bytes = os.path.getsize(part_path)

        state = StreamDownloadState(
            source_url=source_url,
            part_file_path=part_path,
            bytes_downloaded=prior_bytes,
            resumed_from_offset=prior_bytes,
        )
        start_t = time.monotonic()

        try:
            status_code, hdrs, chunks = await asyncio.wait_for(
                stream_fetcher(source_url, prior_bytes, cfg.chunk_size_bytes, cfg.per_chunk_timeout_sec),
                timeout=cfg.per_chunk_timeout_sec,
            )
        except Exception as exc:
            state.error = f"Download interrupted: {_sanitize_error_msg(exc)}"
            return DownloadResult(ok=False, error=state.error), state

        hdr_low = {k.lower(): v for k, v in (hdrs or {}).items()}
        ct = hdr_low.get("content-type")
        state.content_type = ct
        if ct and "html" in ct.lower():
            state.error = "Upstream returned HTML error page instead of PDF."
            return DownloadResult(ok=False, content_type=ct, error=state.error), state

        resumed_ok = status_code == 206 and prior_bytes > 0
        state.supports_range_resume = resumed_ok
        if not resumed_ok:
            # Server sent full body (200 OK) or ignored Range -> reset cleanly from offset 0
            prior_bytes = 0
            state.bytes_downloaded = 0
            state.resumed_from_offset = 0

        if hdr_low.get("content-length"):
            try:
                declared_len = int(hdr_low["content-length"])
                total_expected = prior_bytes + declared_len if resumed_ok else declared_len
                state.expected_total_bytes = total_expected
                if total_expected > cfg.max_total_bytes:
                    state.error = f"Declared PDF size {total_expected} exceeds bounded cap {cfg.max_total_bytes}."
                    return DownloadResult(ok=False, error=state.error), state
            except ValueError:
                pass

        mode = "ab" if resumed_ok else "wb"
        first_chunk_checked = resumed_ok
        try:
            with open(part_path, mode) as fh:
                async def _iter_chunks():
                    if hasattr(chunks, "__aiter__"):
                        async for ch in chunks:
                            yield ch
                    else:
                        for ch in chunks:
                            yield ch

                async for raw_chunk in _iter_chunks():
                    if not raw_chunk:
                        continue
                    if (time.monotonic() - start_t) > cfg.max_total_duration_sec:
                        state.error = "Stream download exceeded cumulative timeout budget."
                        state.partial_sha256 = _compute_file_sha256(part_path, cfg.chunk_size_bytes)
                        return DownloadResult(ok=False, error=state.error), state
                    if state.bytes_downloaded + len(raw_chunk) > cfg.max_total_bytes:
                        state.error = f"Streamed PDF exceeded bounded size limit ({cfg.max_total_bytes} bytes)."
                        return DownloadResult(ok=False, error=state.error), state
                    if not first_chunk_checked:
                        first_chunk_checked = True
                        head_check = raw_chunk[:256].lstrip()
                        if head_check.lower().startswith((b"<!doctype html", b"<html")):
                            state.error = "Stream payload starts with HTML rather than %PDF- header."
                            return DownloadResult(ok=False, error=state.error), state
                        if not head_check.startswith(b"%PDF-"):
                            state.error = "Stream payload missing %PDF- header."
                            return DownloadResult(ok=False, error=state.error), state
                    fh.write(raw_chunk)
                    state.bytes_downloaded += len(raw_chunk)
        except Exception as exc:
            state.error = f"Stream interrupted after {state.bytes_downloaded} bytes: {_sanitize_error_msg(exc)}"
            if os.path.exists(part_path) and state.bytes_downloaded > 0:
                state.partial_sha256 = _compute_file_sha256(part_path, cfg.chunk_size_bytes)
            return DownloadResult(ok=False, error=state.error), state

        if state.bytes_downloaded <= 0 or not os.path.exists(part_path):
            state.error = "Downloaded stream is empty."
            return DownloadResult(ok=False, error=state.error), state

        if state.expected_total_bytes and state.bytes_downloaded < state.expected_total_bytes:
            state.error = (
                f"Truncated stream: received {state.bytes_downloaded} of {state.expected_total_bytes} bytes."
            )
            state.partial_sha256 = _compute_file_sha256(part_path, cfg.chunk_size_bytes)
            return DownloadResult(ok=False, error=state.error), state

        # Validate PDF header + EOF trailer without reading full file into RAM
        with open(part_path, "rb") as fh:
            head_b = fh.read(64)
            fh.seek(max(0, state.bytes_downloaded - 1024))
            tail_b = fh.read(1024)
        if b"%PDF-" not in head_b or (b"%%EOF" not in tail_b and b"endobj" not in tail_b):
            state.error = "Incomplete or malformed PDF stream: missing %%EOF/endobj trailer."
            state.partial_sha256 = _compute_file_sha256(part_path, cfg.chunk_size_bytes)
            return DownloadResult(ok=False, error=state.error), state

        checksum = _compute_file_sha256(part_path, cfg.chunk_size_bytes)
        state.partial_sha256 = checksum
        state.completed = True

        dup_row = (
            await session.execute(
                select(CurriculumIngestionRecord)
                .where(
                    CurriculumIngestionRecord.board_code == board_code,
                    CurriculumIngestionRecord.academic_year == academic_year,
                    CurriculumIngestionRecord.checksum_sha256 == checksum,
                    CurriculumIngestionRecord.ingestion_status != "rejected",
                )
                .limit(1)
            )
        ).scalar_one_or_none()

        return (
            DownloadResult(
                ok=True,
                content_bytes=b"",  # Kept on disk in state.part_file_path for memory safety
                checksum_sha256=checksum,
                content_type=ct or "application/pdf",
                retrieved_at=ref_now,
                duplicate_document_id=dup_row.document_id if dup_row else None,
            ),
            state,
        )


# ============================================================================
# 4. Pluggable OCRAdapter
# ============================================================================


@dataclass
class OCRPageResult:
    page_number: int
    text: str
    confidence: float
    uncertain: bool


class OCRAdapter(Protocol):
    async def extract_page_text(self, page_number: int, page_bytes: bytes, *, language_hint: str = "en-IN") -> OCRPageResult: ...


class UnavailableOCRAdapter:
    """Fail-closed default when no OCR engine is configured: never fabricates scanned text."""

    async def extract_page_text(self, page_number: int, page_bytes: bytes, *, language_hint: str = "en-IN") -> OCRPageResult:
        return OCRPageResult(page_number=page_number, text="", confidence=0.0, uncertain=True)


def is_garbled_telugu_text(text: str) -> bool:
    """
    Detect corrupted/garbled OCR or legacy-font Indic text (replacement chars,
    orphan Telugu combining vowel signs/virama without base consonants, or broken Latin1 diacritics).
    """
    s = (text or "").strip()
    if not s:
        return False
    if "\ufffd" in s:
        return True
    # Broken non-math Latin-1 diacritics mixed alongside Telugu/English text
    bad_latin1 = sum(1 for c in s if ("\u00A1" <= c <= "\u00FF") and c not in "\u00b0\u00b2\u00b3\u00d7\u00f7\u00b1\u00a9")
    if bad_latin1 >= 2:
        return True
    # Orphan Telugu vowel signs / virama at start of whitespace tokens
    orphan_combining = len(re.findall(r"(?:^|\s)[\u0C3E-\u0C4D\u0C55\u0C56\u0C62\u0C63]", s))
    if orphan_combining >= 2:
        return True
    return False


class CallableOCRAdapter:
    """Adapter wrapping a deterministic or external OCR callable cleanly."""

    def __init__(self, fn: Callable[[int, bytes, str], Tuple[str, float]]):
        self._fn = fn

    async def extract_page_text(self, page_number: int, page_bytes: bytes, *, language_hint: str = "en-IN") -> OCRPageResult:
        text, conf = self._fn(page_number, page_bytes, language_hint)
        c = max(0.0, min(1.0, float(conf)))
        garbled = is_garbled_telugu_text(text or "")
        return OCRPageResult(
            page_number=page_number,
            text=text or "",
            confidence=c,
            uncertain=c < 0.75 or garbled or not bool((text or "").strip()),
        )


# ============================================================================
# 5. PDFTextExtractor
# ============================================================================


@dataclass
class ExtractedPage:
    page_number: int
    text: str
    is_scanned: bool = False
    ocr_used: bool = False
    ocr_confidence: float = 1.0
    uncertain: bool = False
    legacy_indic_glyphs_dropped: int = 0
    source_kind: str = "pdf_unicode"
    garbled_text_detected: bool = False


@dataclass
class TextExtractionResult:
    ok: bool
    pages: List[ExtractedPage] = field(default_factory=list)
    missing_pages: List[int] = field(default_factory=list)
    ocr_used: bool = False
    ocr_uncertain: bool = False
    legacy_telugu_font_detected: bool = False
    legacy_font_names: List[str] = field(default_factory=list)
    ocr_recommended_pages: List[int] = field(default_factory=list)
    error: Optional[str] = None


_STREAM_RE = re.compile(rb"stream(?:\r\n|\r|\n)(.*?)(?:\r\n|\r|\n)endstream", re.DOTALL)
_PDF_LIT_RE = re.compile(r"\((?:\\.|[^\\)])*\)")
_PDF_HEX_RE = re.compile(r"<([0-9A-Fa-f]{4,})>")


_OCTAL_ESCAPE_RE = re.compile(r"\\([0-7]{1,3})")
_PDF_DOC_OCTAL_MAP = {
    0o221: "'",
    0o222: "'",
    0o223: '"',
    0o224: '"',
    0o225: "*",
    0o226: "-",
    0o227: "--",
    0o251: "(c)",
}


def _unescape_pdf_literal(token: str) -> str:
    inner = token[1:-1]
    out: List[str] = []
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == "\\" and i + 1 < len(inner):
            nxt = inner[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
            if nxt in ("\\", "(", ")"):
                out.append(nxt)
                i += 2
                continue
            if "0" <= nxt <= "7":
                oct_digits = nxt
                j = i + 2
                while j < len(inner) and len(oct_digits) < 3 and "0" <= inner[j] <= "7":
                    oct_digits += inner[j]
                    j += 1
                code = int(oct_digits, 8)
                if code in _PDF_DOC_OCTAL_MAP:
                    out.append(_PDF_DOC_OCTAL_MAP[code])
                elif 32 <= code <= 126:
                    out.append(chr(code))
                i = j
                continue
        out.append(ch)
        i += 1
    cleaned = "".join(out)
    # Remove control characters that corrupt UTF-8/SQL text
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)


def _parse_tounicode_cmap(stream_bytes: bytes, cmap: Dict[str, str]) -> None:
    """Extract simple beginbfchar / beginbfrange hex->Unicode mappings from PDF CMap streams."""
    try:
        txt = stream_bytes.decode("latin-1", errors="ignore")
    except Exception:
        return
    if "beginbfchar" in txt:
        for block in re.findall(r"beginbfchar(.*?)endbfchar", txt, flags=re.S):
            for src_hex, dst_hex in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
                try:
                    raw_dst = bytes.fromhex(dst_hex)
                    dec = raw_dst.decode("utf-16-be", errors="ignore") if len(raw_dst) % 2 == 0 else ""
                    if dec:
                        cmap[src_hex.upper()] = dec
                except Exception:
                    pass
    if "beginbfrange" in txt:
        for block in re.findall(r"beginbfrange(.*?)endbfrange", txt, flags=re.S):
            for s_hex, e_hex, d_hex in re.findall(
                r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block
            ):
                try:
                    s_i = int(s_hex, 16)
                    e_i = int(e_hex, 16)
                    d_i = int(d_hex, 16)
                    if 0 <= (e_i - s_i) <= 256:
                        width = len(s_hex)
                        for offset in range(e_i - s_i + 1):
                            k = f"{s_i + offset:0{width}X}"
                            cmap[k] = chr(d_i + offset)
                except Exception:
                    pass


def _decode_pdf_hex_string(hex_str: str, cmap: Optional[Dict[str, str]] = None) -> str:
    up = hex_str.upper()
    if cmap:
        if up in cmap:
            return cmap[up]
        if len(up) % 4 == 0 and len(up) >= 4:
            mapped = [cmap.get(up[i : i + 4], "") for i in range(0, len(up), 4)]
            if any(mapped):
                return "".join(mapped)
    try:
        raw = bytes.fromhex(hex_str)
    except ValueError:
        return ""
    if raw.startswith(b"\xfe\xff"):
        try:
            return raw[2:].decode("utf-16-be", errors="ignore")
        except Exception:
            return ""
    try:
        return raw.decode("utf-8", errors="ignore")
    except Exception:
        return ""


_BINARY_META_MARKERS = (
    b"<?xpacket",
    b"<x:xmpmeta",
    b"/CIDInit",
    b"IdentityAdobe",
    b"AdobeIdentity",
    b"/G100/",
    b"Bookman Old Style",
    b"PDFXC",
)

# Legacy non-Unicode Telugu font families observed in AP/TS SCERT PDFs (AC3 / DEF-07).
# Subsets embed custom CID glyph tables without reliable ToUnicode mappings, so
# deterministic byte->Unicode decoding is unsafe across font subsets.
_LEGACY_INDIC_FONT_BASE_RE = re.compile(
    r"^(?:priyaanka|anu(?:tel|script|\d|$)|shree|pallavi|bapu|natyamayuri|"
    r"hemalatha|kaveri|padma|sree(?:\d|$)|vani)",
    re.IGNORECASE,
)
_LEGACY_SHIFTED_LATIN_PREFIX_RE = re.compile(r"(?:^|\s)[+,¸&][a-z]{2,}")


def detect_legacy_indic_fonts(content_bytes: bytes) -> List[str]:
    """Inspect PDF font descriptors and subset resource names for non-Unicode legacy Telugu font families."""
    if not content_bytes:
        return []
    found: List[str] = []
    seen: set[str] = set()
    scan_bytes = content_bytes[: min(len(content_bytes), 12 * 1024 * 1024)]
    for m in re.finditer(
        rb"/(?:BaseFont|FontName)\s*/([A-Za-z0-9_+,.\-]+)|/([A-Z]{6}\+[A-Za-z0-9_+,.\-]+)",
        scan_bytes,
    ):
        raw_name = m.group(1) or m.group(2)
        try:
            name_str = raw_name.decode("ascii", errors="ignore").strip()
        except Exception:
            continue
        stripped = re.sub(r"^[A-Z]{6}\+", "", name_str)
        if _LEGACY_INDIC_FONT_BASE_RE.match(stripped):
            key = stripped.lower()
            if key not in seen:
                seen.add(key)
                found.append(stripped)
    return found


def _looks_like_legacy_glyph_garble(s: str) -> bool:
    """Detect Anu/Shree/Priyaanka legacy 8-bit glyph strings and dense CID symbol noise."""
    if not s:
        return False
    # Replacement chars from non-UTF8 8-bit legacy Telugu/Latin-1 bytes ("\xb8amagra", "n<\xf3s")
    if "\ufffd" in s:
        return True
    # Shifted 8-bit font strings like "+ree distribution by ¸amagra", ",overnment", "&ndhra"
    if _LEGACY_SHIFTED_LATIN_PREFIX_RE.search(s):
        return True
    # Legacy Windows-1252 / Latin-1 extended bytes from 8-bit Telugu fonts ("n<ós«jáT+ 7", "nqTqã")
    non_math_latin1 = sum(
        1
        for c in s
        if ("\u00A1" <= c <= "\u00FF") and c not in "\u00b0\u00b2\u00b3\u00d7\u00f7\u00b1\u00a9"
    )
    if non_math_latin1 >= 1:
        return True
    # Control / backspace / form-feed artifacts in symbol streams ("@Z:,)#MP[C(;9\f\b...")
    if any(ord(c) < 32 and c not in "\r\n\t" for c in s):
        return True
    # Dense special-symbol CID clusters without genuine English lowercase words
    weird_syms = sum(1 for c in s if c in "@#$~`|\\")
    if weird_syms >= 2 and not re.search(r"[a-z]{3,}", s) and not re.search(r"\\(?:frac|sqrt|sin|cos|tan|text|cdot|times)\b", s):
        return True
    return False


def _is_clean_extracted_text_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if "\x00" in s or "IdentityAdobe" in s or "/Helv 0 Tf" in s or "/G100" in s:
        return False
    if re.search(r"\d{8,},\d+;\d{8,}", s):
        return False
    if re.search(r"\.(?:indd|qxd)\b", s, re.IGNORECASE):
        return False
    if _looks_like_legacy_glyph_garble(s):
        return False
    # Accept strictly ASCII printable, Telugu Unicode, and standard Latin/math symbols (reject binary UTF-8 mojibake)
    good_chars = sum(
        1
        for c in s
        if (32 <= ord(c) <= 126)
        or ("\u0C00" <= c <= "\u0C7F")
        or ("\u2010" <= c <= "\u22FF")
        or c in "\u00b0\u00b2\u00b3\u00d7\u00f7\u00b1"
    )
    if (good_chars / max(1, len(s))) < 0.90:
        return False
    # Require at least one readable word (3+ English letters or 2+ Telugu codepoints) or clean math formula
    return bool(
        re.search(
            r"[A-Za-z]{3,}|[\u0C00-\u0C7F]{2,}|[A-Za-z0-9\)]\s*[=+\-*/^]\s*[A-Za-z0-9\\(]|\\(?:frac|sqrt|sin|cos|tan)\b",
            s,
        )
    )


_PDF_POSITIONED_OP_RE = re.compile(
    r"(\bBT\b|\bET\b|\bT\*|"
    r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(T[dD])\b|"
    r"-?\d+(?:\.\d+)?\s+-?\d+(?:\.\d+)?\s+-?\d+(?:\.\d+)?\s+-?\d+(?:\.\d+)?\s+-?\d+(?:\.\d+)?\s+(-?\d+(?:\.\d+)?)\s+Tm\b|"
    r"\[((?:\((?:\\.|[^\\()])*\)|[^()\[\]])*)\]\s*TJ|"
    r"(\((?:\\.|[^\\()])*\)|<[0-9A-Fa-f]{2,}>)\s*Tj)"
)


def _decode_tj_array_body(array_body: str, parts: List[str], cmap: Optional[Dict[str, str]]) -> None:
    tokens = re.finditer(
        r"(\((?:\\.|[^\\)])*\)|<[0-9A-Fa-f]{2,}>|(?<![A-Za-z])-\d+(?:\.\d+)?)",
        array_body,
    )
    for tok in tokens:
        val = tok.group(1)
        if val.startswith("("):
            parts.append(_unescape_pdf_literal(val))
        elif val.startswith("<"):
            dec = _decode_pdf_hex_string(val[1:-1], cmap=cmap)
            if dec:
                parts.append(dec)
        else:
            try:
                if float(val) <= -120.0 and parts and not parts[-1].endswith(" "):
                    parts.append(" ")
            except ValueError:
                pass


def _extract_pdf_operators_text(
    stream_text: str,
    cmap: Optional[Dict[str, str]] = None,
    *,
    return_stats: bool = False,
):
    if any(tok in stream_text for tok in ("<?xpacket", "x:xmpmeta", "IdentityAdobe", "/CIDInit")):
        return ("", 0) if return_stats else ""

    lines: List[str] = []
    dropped_legacy = 0
    has_positioning_ops = bool(re.search(r"\b(?:Td|TD|T\*|Tm)\b", stream_text))

    def _flush_parts(buf: List[str]) -> None:
        nonlocal dropped_legacy
        joined = " ".join("".join(buf).split()).strip()
        buf.clear()
        if not joined:
            return
        if _is_clean_extracted_text_line(joined):
            lines.append(joined)
        elif _looks_like_legacy_glyph_garble(joined):
            dropped_legacy += 1

    if has_positioning_ops:
        parts: List[str] = []
        prev_tm_y: Optional[float] = None
        for m in _PDF_POSITIONED_OP_RE.finditer(stream_text):
            full_tok = m.group(1)
            if full_tok in ("BT", "ET", "T*"):
                _flush_parts(parts)
                if full_tok in ("BT", "ET"):
                    prev_tm_y = None
                continue
            if m.group(4):  # Td or TD
                dx = float(m.group(2))
                dy = float(m.group(3))
                op = m.group(4)
                if op == "TD" or abs(dy) >= 1.5 or dx <= -40.0:
                    _flush_parts(parts)
                continue
            if m.group(5):  # Tm f_y coordinate
                fy = float(m.group(5))
                if prev_tm_y is not None and abs(fy - prev_tm_y) >= 1.5:
                    _flush_parts(parts)
                prev_tm_y = fy
                continue
            if m.group(6) is not None:  # [...] TJ
                _decode_tj_array_body(m.group(6), parts, cmap)
                continue
            if m.group(7):  # (...) Tj or <...> Tj
                val = m.group(7)
                if val.startswith("("):
                    parts.append(_unescape_pdf_literal(val))
                else:
                    dec = _decode_pdf_hex_string(val[1:-1], cmap=cmap)
                    if dec:
                        parts.append(dec)
        _flush_parts(parts)
    else:
        # Backward-compatible line-by-line extraction for simple synthetic streams without Td/TD/T*
        for raw_line in stream_text.splitlines():
            if not any(op in raw_line for op in ("Tj", "TJ", "BT", "('", '("', ")")) and "<" not in raw_line:
                continue
            parts = []
            tokens = re.finditer(
                r"(\((?:\\.|[^\\)])*\)|<[0-9A-Fa-f]{2,}>|(?<![A-Za-z])-\d+(?:\.\d+)?(?=\s*\())",
                raw_line,
            )
            for tok in tokens:
                val = tok.group(1)
                if val.startswith("("):
                    parts.append(_unescape_pdf_literal(val))
                elif val.startswith("<"):
                    dec = _decode_pdf_hex_string(val[1:-1], cmap=cmap)
                    if dec:
                        parts.append(dec)
                else:
                    try:
                        if float(val) <= -120.0 and parts and not parts[-1].endswith(" "):
                            parts.append(" ")
                    except ValueError:
                        pass
            _flush_parts(parts)

    if not lines and "BT" not in stream_text:
        return ("", dropped_legacy) if return_stats else ""
    out = "\n".join(lines)
    return (out, dropped_legacy) if return_stats else out


class PDFTextExtractor:
    """
    Pure-Python deterministic PDF, text, and HTML extractor:
    - Decompresses FlateDecode streams via zlib & extracts BT/ET text operators + UTF-16BE Telugu
    - Handles explicit page objects / streams, multi-column pipes, and `[PAGE N]` splits
    - Detects image-only scanned PDF pages and routes cleanly through optional OCRAdapter
    - Detects corrupt/malformed PDFs without fabricating text
    """

    @classmethod
    async def extract(
        cls,
        content_bytes: bytes,
        *,
        document_format: str,
        language_hint: str = "en-IN",
        ocr_adapter: Optional[OCRAdapter] = None,
    ) -> TextExtractionResult:
        if not content_bytes:
            return TextExtractionResult(ok=False, error="Empty document bytes.")

        if document_format in ("text", "html"):
            return cls._extract_text_or_html(content_bytes, document_format=document_format)

        if document_format not in ("pdf", "scanned_pdf"):
            return TextExtractionResult(ok=False, error=f"Unsupported or unreadable document format: {document_format}")

        if b"%%EOF" not in content_bytes[-1024:] and b"endobj" not in content_bytes:
            return TextExtractionResult(ok=False, error="Malformed or truncated PDF: missing trailer/EOF markers.")

        raw_streams = _STREAM_RE.findall(content_bytes)
        if not raw_streams and document_format == "pdf":
            return TextExtractionResult(ok=False, error="Malformed PDF: no readable content streams found.")

        legacy_fonts = detect_legacy_indic_fonts(content_bytes)
        decompressed_streams: List[Tuple[bytes, bytes]] = []
        cmap: Dict[str, str] = {}
        seen_legacy_low = {f.lower() for f in legacy_fonts}
        for st in raw_streams:
            try:
                dec = zlib.decompress(st)
            except zlib.error:
                dec = st
            if dec and (b"beginbfchar" in dec or b"beginbfrange" in dec):
                _parse_tounicode_cmap(dec, cmap)
            if dec and (b"/BaseFont" in dec or b"/FontName" in dec):
                for lf in detect_legacy_indic_fonts(dec):
                    if lf.lower() not in seen_legacy_low:
                        seen_legacy_low.add(lf.lower())
                        legacy_fonts.append(lf)
            decompressed_streams.append((st, dec))

        extracted_stream_items: List[Tuple[bytes, bytes, str, int]] = []
        image_stream_count = 0
        total_legacy_dropped = 0
        for st, decompressed in decompressed_streams:
            text_candidate = ""
            dropped_count = 0
            if decompressed:
                if any(marker in decompressed for marker in _BINARY_META_MARKERS):
                    continue
                # PDF operator streams are mostly ASCII; binary image/font payloads have high non-ASCII ratio
                sample_head = decompressed[:2048]
                ascii_ok = sum(1 for b in sample_head if b in (9, 10, 13) or (32 <= b <= 126))
                is_utf16_hex_stream = b"<FEFF" in sample_head.upper()
                if not is_utf16_hex_stream and (ascii_ok / max(1, len(sample_head))) < 0.75:
                    continue
                has_text_ops = (b"BT" in decompressed and (b"Tj" in decompressed or b"TJ" in decompressed)) or (
                    b")Tj" in decompressed or b") Tj" in decompressed or b"]TJ" in decompressed or b"] TJ" in decompressed
                )
                if has_text_ops:
                    stream_str = decompressed.decode("utf-8", errors="replace")
                    text_candidate, dropped_count = _extract_pdf_operators_text(
                        stream_str, cmap=cmap or None, return_stats=True
                    )
                    total_legacy_dropped += dropped_count
                elif len(st) > 16 and (b"/Image" in content_bytes or document_format == "scanned_pdf"):
                    image_stream_count += 1
                    continue

            if text_candidate.strip() or dropped_count > 0:
                extracted_stream_items.append((st, decompressed, text_candidate.strip(), dropped_count))

        pages: List[ExtractedPage] = []
        ocr_used_flag = False
        ocr_uncertain_flag = False
        legacy_detected = bool(legacy_fonts or total_legacy_dropped > 0)
        ocr_recommended: List[int] = []

        if extracted_stream_items:
            extracted_stream_texts = [t for _st, _dec, t, _dr in extracted_stream_items if t]
            combined_stream = "\n".join(extracted_stream_texts)
            if re.search(r"\[PAGE\s+\d+\]", combined_stream, re.IGNORECASE):
                res_marked = cls._split_marked_pages(combined_stream)
                res_marked.legacy_telugu_font_detected = legacy_detected
                res_marked.legacy_font_names = legacy_fonts
                if legacy_detected and total_legacy_dropped > 0:
                    res_marked.ocr_uncertain = True
                return res_marked

            custom_ocr_supplied = ocr_adapter is not None and not isinstance(ocr_adapter, UnavailableOCRAdapter)
            for idx, (raw_st, dec_st, txt, dropped_count) in enumerate(extracted_stream_items, start=1):
                pg_text = txt
                pg_ocr_used = False
                pg_ocr_conf = 1.0
                pg_uncertain = False
                pg_garbled = is_garbled_telugu_text(pg_text)
                pg_source_kind = "pdf_unicode"
                has_unicode_te = any("\u0C00" <= c <= "\u0C7F" for c in pg_text)
                needs_ocr = (dropped_count > 0 and not has_unicode_te) or (not pg_text and bool(legacy_fonts)) or pg_garbled
                if needs_ocr:
                    ocr_recommended.append(idx)
                    if custom_ocr_supplied and ocr_adapter is not None:
                        ocr_res = await ocr_adapter.extract_page_text(
                            idx, dec_st or raw_st, language_hint="te-IN+en-IN"
                        )
                        ocr_used_flag = True
                        pg_ocr_used = True
                        pg_ocr_conf = ocr_res.confidence
                        ocr_garbled = is_garbled_telugu_text(ocr_res.text)
                        if ocr_res.uncertain or ocr_res.confidence < 0.75 or ocr_garbled or not ocr_res.text.strip():
                            pg_uncertain = True
                            ocr_uncertain_flag = True
                            pg_garbled = pg_garbled or ocr_garbled
                            pg_source_kind = "unreadable_legacy_glyphs" if not pg_text.strip() else "mixed_uncertain"
                        if ocr_res.text.strip() and not ocr_res.uncertain and ocr_res.confidence >= 0.75 and not ocr_garbled:
                            pg_source_kind = "mixed_pdf_and_ocr" if pg_text.strip() else "ocr_generated"
                            pg_text = (pg_text + "\n" if pg_text else "") + f"[OCR te-IN p.{idx}]\n{ocr_res.text.strip()}"
                    else:
                        # Legacy non-Unicode Indic glyphs were stripped without OCR -> flag uncertainty honestly
                        pg_uncertain = True
                        ocr_uncertain_flag = True
                        pg_source_kind = "unreadable_legacy_glyphs" if not pg_text.strip() else "mixed_uncertain"
                if pg_text.strip() or pg_ocr_used:
                    pages.append(
                        ExtractedPage(
                            page_number=idx,
                            text=pg_text,
                            ocr_used=pg_ocr_used,
                            ocr_confidence=pg_ocr_conf,
                            uncertain=pg_uncertain,
                            legacy_indic_glyphs_dropped=dropped_count,
                            source_kind=pg_source_kind,
                            garbled_text_detected=pg_garbled,
                        )
                    )
        elif document_format == "scanned_pdf" or image_stream_count > 0:
            adapter = ocr_adapter or UnavailableOCRAdapter()
            img_streams = raw_streams if raw_streams else [content_bytes]
            for idx, st_bytes in enumerate(img_streams, start=1):
                ocr_res = await adapter.extract_page_text(idx, st_bytes, language_hint=language_hint)
                ocr_used_flag = True
                if ocr_res.uncertain or ocr_res.confidence < 0.75:
                    ocr_uncertain_flag = True
                pages.append(
                    ExtractedPage(
                        page_number=idx,
                        text=ocr_res.text,
                        is_scanned=True,
                        ocr_used=True,
                        ocr_confidence=ocr_res.confidence,
                        uncertain=ocr_res.uncertain,
                    )
                )
            if all(not p.text.strip() for p in pages):
                return TextExtractionResult(
                    ok=False,
                    pages=pages,
                    ocr_used=True,
                    ocr_uncertain=True,
                    legacy_telugu_font_detected=legacy_detected,
                    legacy_font_names=legacy_fonts,
                    ocr_recommended_pages=ocr_recommended,
                    error="Scanned PDF detected but no OCR text could be reliably extracted.",
                )
        else:
            return TextExtractionResult(
                ok=False,
                legacy_telugu_font_detected=legacy_detected,
                legacy_font_names=legacy_fonts,
                error="PDF contains no extractable text streams.",
            )

        if not pages:
            return TextExtractionResult(
                ok=False,
                legacy_telugu_font_detected=legacy_detected,
                legacy_font_names=legacy_fonts,
                ocr_recommended_pages=ocr_recommended,
                error="PDF text streams contained only unverified legacy glyph or noise streams.",
            )

        missing = [p.page_number for p in pages if not p.text.strip()]
        return TextExtractionResult(
            ok=True,
            pages=pages,
            missing_pages=missing,
            ocr_used=ocr_used_flag,
            ocr_uncertain=ocr_uncertain_flag,
            legacy_telugu_font_detected=legacy_detected,
            legacy_font_names=legacy_fonts,
            ocr_recommended_pages=ocr_recommended,
        )

    @classmethod
    def _extract_text_or_html(cls, content_bytes: bytes, *, document_format: str) -> TextExtractionResult:
        try:
            text = content_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return TextExtractionResult(ok=False, error="Invalid UTF-8 encoding in document.")
        if document_format == "html":
            text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.IGNORECASE | re.DOTALL)
            text = re.sub(r"</(?:tr|p|div|li|h[1-6])>", "\n", text, flags=re.IGNORECASE)
            text = re.sub(r"</(?:td|th)>", " | ", text, flags=re.IGNORECASE)
            text = re.sub(r"<[^>]+>", " ", text)
            text = "\n".join(" ".join(ln.split()) for ln in text.splitlines() if ln.strip())
        if not text.strip():
            return TextExtractionResult(ok=False, error="Extracted document text is empty.")
        if re.search(r"\[PAGE\s+\d+\]", text, re.IGNORECASE):
            return cls._split_marked_pages(text)
        return TextExtractionResult(ok=True, pages=[ExtractedPage(page_number=1, text=text)])

    @staticmethod
    def _split_marked_pages(text: str) -> TextExtractionResult:
        chunks = re.split(r"(\[PAGE\s+\d+\])", text, flags=re.IGNORECASE)
        by_num: Dict[int, str] = {}
        cur_page = 1
        for chunk in chunks:
            m = re.fullmatch(r"\[PAGE\s+(\d+)\]", chunk.strip(), flags=re.IGNORECASE)
            if m:
                cur_page = int(m.group(1))
                by_num.setdefault(cur_page, "")
            else:
                if chunk.strip():
                    by_num[cur_page] = (by_num.get(cur_page, "") + "\n" + chunk.strip()).strip()
        if not by_num:
            return TextExtractionResult(ok=True, pages=[ExtractedPage(page_number=1, text=text)])
        max_p = max(by_num.keys())
        pages: List[ExtractedPage] = []
        missing: List[int] = []
        for p_num in range(1, max_p + 1):
            p_txt = by_num.get(p_num, "").strip()
            if not p_txt:
                missing.append(p_num)
            pages.append(ExtractedPage(page_number=p_num, text=p_txt))
        return TextExtractionResult(ok=True, pages=pages, missing_pages=missing)

    @classmethod
    async def extract_from_file_chunked(
        cls,
        file_path: str,
        *,
        window_bytes: int = 2 * 1024 * 1024,
        max_single_stream_bytes: int = 8 * 1024 * 1024,
        start_stream_index: int = 0,
        max_streams_to_process: Optional[int] = None,
        language_hint: str = "en-IN",
        ocr_adapter: Optional[OCRAdapter] = None,
    ) -> Tuple[TextExtractionResult, Dict[str, Any]]:
        """
        Memory-bounded incremental stream extractor for large (>25 MB) PDF files on disk.
        Scans `stream ... endstream` blocks in sliding file windows without loading the full
        PDF into memory, and supports `start_stream_index` / `max_streams_to_process`
        checkpoints for partial ingestion recovery.
        """
        if not os.path.exists(file_path):
            return TextExtractionResult(ok=False, error="Streamed PDF file not found."), {
                "streams_scanned": 0,
                "next_stream_index": start_stream_index,
                "completed_eof": False,
            }

        file_size = os.path.getsize(file_path)
        with open(file_path, "rb") as fh:
            head_b = fh.read(64)
            fh.seek(max(0, file_size - 1024))
            tail_b = fh.read(1024)
        if b"%PDF-" not in head_b or (b"%%EOF" not in tail_b and b"endobj" not in tail_b):
            return TextExtractionResult(ok=False, error="Malformed or truncated PDF: missing trailer/EOF markers."), {
                "streams_scanned": 0,
                "next_stream_index": start_stream_index,
                "completed_eof": False,
            }

        pages: List[ExtractedPage] = []
        cmap: Dict[str, str] = {}
        legacy_fonts: List[str] = []
        seen_legacy_low: set[str] = set()
        ocr_recommended: List[int] = []
        total_legacy_dropped = 0
        ocr_used_flag = False
        ocr_uncertain_flag = False
        custom_ocr_supplied = ocr_adapter is not None and not isinstance(ocr_adapter, UnavailableOCRAdapter)

        buf = b""
        stream_idx = 0
        processed_count = 0
        reached_eof = True
        page_counter = max(0, start_stream_index)

        with open(file_path, "rb") as fh:
            while True:
                chunk = fh.read(window_bytes)
                buf += chunk
                # Scan uncompressed font descriptors in current window (bounded RAM)
                for lf in detect_legacy_indic_fonts(buf[: min(len(buf), window_bytes)]):
                    if lf.lower() not in seen_legacy_low:
                        seen_legacy_low.add(lf.lower())
                        legacy_fonts.append(lf)

                pos = 0
                while True:
                    m_start = re.search(rb"stream(?:\r\n|\r|\n)", buf[pos:])
                    if not m_start:
                        break
                    if (
                        stream_idx >= start_stream_index
                        and max_streams_to_process is not None
                        and processed_count >= max_streams_to_process
                    ):
                        reached_eof = False
                        break
                    s_body_start = pos + m_start.end()
                    m_end = re.search(rb"(?:\r\n|\r|\n)endstream", buf[s_body_start:])
                    if not m_end:
                        # Stream spans across window boundary; hold from `stream` token unless oversized
                        hold_from = pos + m_start.start()
                        if len(buf) - hold_from > max_single_stream_bytes:
                            # Skip pathological oversized binary/image stream without blowing RAM
                            pos = s_body_start
                            stream_idx += 1
                            continue
                        buf = buf[hold_from:]
                        pos = 0
                        break

                    s_body_end = s_body_start + m_end.start()
                    pos = s_body_start + m_end.end()
                    raw_st = buf[s_body_start:s_body_end]
                    current_idx = stream_idx
                    stream_idx += 1

                    if current_idx < start_stream_index:
                        continue
                    if max_streams_to_process is not None and processed_count >= max_streams_to_process:
                        reached_eof = False
                        break

                    processed_count += 1
                    try:
                        dec = zlib.decompress(raw_st)
                    except zlib.error:
                        dec = raw_st

                    if dec and (b"beginbfchar" in dec or b"beginbfrange" in dec):
                        _parse_tounicode_cmap(dec, cmap)
                    if dec and (b"/BaseFont" in dec or b"/FontName" in dec):
                        for lf in detect_legacy_indic_fonts(dec):
                            if lf.lower() not in seen_legacy_low:
                                seen_legacy_low.add(lf.lower())
                                legacy_fonts.append(lf)

                    if not dec or any(marker in dec for marker in _BINARY_META_MARKERS):
                        continue
                    sample_head = dec[:2048]
                    ascii_ok = sum(1 for b in sample_head if b in (9, 10, 13) or (32 <= b <= 126))
                    is_utf16_hex_stream = b"<FEFF" in sample_head.upper()
                    if not is_utf16_hex_stream and (ascii_ok / max(1, len(sample_head))) < 0.75:
                        continue

                    has_text_ops = (b"BT" in dec and (b"Tj" in dec or b"TJ" in dec)) or (
                        b")Tj" in dec or b") Tj" in dec or b"]TJ" in dec or b"] TJ" in dec
                    )
                    if not has_text_ops:
                        continue

                    stream_str = dec.decode("utf-8", errors="replace")
                    txt_cand, dropped_count = _extract_pdf_operators_text(
                        stream_str, cmap=cmap or None, return_stats=True
                    )
                    total_legacy_dropped += dropped_count
                    txt_clean = txt_cand.strip()
                    if txt_clean or dropped_count > 0:
                        page_counter += 1
                        pg_ocr_used = False
                        pg_ocr_conf = 1.0
                        pg_uncertain = False
                        has_te = any("\u0C00" <= c <= "\u0C7F" for c in txt_clean)
                        if (dropped_count > 0 and not has_te) or (not txt_clean and legacy_fonts):
                            ocr_recommended.append(page_counter)
                            if custom_ocr_supplied and ocr_adapter is not None:
                                ocr_res = await ocr_adapter.extract_page_text(
                                    page_counter, dec, language_hint="te-IN+en-IN"
                                )
                                ocr_used_flag = True
                                pg_ocr_used = True
                                pg_ocr_conf = ocr_res.confidence
                                if ocr_res.uncertain or ocr_res.confidence < 0.75 or not ocr_res.text.strip():
                                    pg_uncertain = True
                                    ocr_uncertain_flag = True
                                elif ocr_res.text.strip():
                                    txt_clean = (
                                        (txt_clean + "\n" if txt_clean else "")
                                        + f"[OCR te-IN p.{page_counter}]\n{ocr_res.text.strip()}"
                                    )
                            else:
                                pg_uncertain = True
                                ocr_uncertain_flag = True
                        if txt_clean or pg_ocr_used:
                            pages.append(
                                ExtractedPage(
                                    page_number=page_counter,
                                    text=txt_clean,
                                    ocr_used=pg_ocr_used,
                                    ocr_confidence=pg_ocr_conf,
                                    uncertain=pg_uncertain,
                                    legacy_indic_glyphs_dropped=dropped_count,
                                )
                            )

                if not reached_eof:
                    break
                if pos > 0:
                    # Keep only tiny tail in case `stream` keyword straddled boundary
                    buf = buf[max(pos, len(buf) - 64) :]
                if not chunk:
                    break

        legacy_detected = bool(legacy_fonts or total_legacy_dropped > 0)
        checkpoint = {
            "streams_scanned": stream_idx,
            "processed_streams": processed_count,
            "next_stream_index": stream_idx if reached_eof else (start_stream_index + processed_count),
            "completed_eof": reached_eof,
            "file_size_bytes": file_size,
        }
        if not pages:
            return (
                TextExtractionResult(
                    ok=False,
                    legacy_telugu_font_detected=legacy_detected,
                    legacy_font_names=legacy_fonts,
                    ocr_recommended_pages=ocr_recommended,
                    error="Streamed PDF contained no extractable clean text streams.",
                ),
                checkpoint,
            )
        missing = [p.page_number for p in pages if not p.text.strip()]
        return (
            TextExtractionResult(
                ok=True,
                pages=pages,
                missing_pages=missing,
                ocr_used=ocr_used_flag,
                ocr_uncertain=ocr_uncertain_flag,
                legacy_telugu_font_detected=legacy_detected,
                legacy_font_names=legacy_fonts,
                ocr_recommended_pages=ocr_recommended,
            ),
            checkpoint,
        )


# ============================================================================
# 6. CurriculumStructureParser
# ============================================================================


@dataclass
class ParsedChapter:
    unit_name: Optional[str]
    chapter_number: int
    chapter_title: str
    chapter_title_telugu: Optional[str]
    topic_title: str
    learning_outcomes: List[str]
    outcome_source: str  # "official_extracted" | "unavailable"
    source_page: int
    raw_column_or_table: bool = False


@dataclass
class ParsedCurriculumStructure:
    declared_board: Optional[str] = None
    declared_academic_year: Optional[str] = None
    declared_class_or_year: Optional[int] = None
    declared_stream: Optional[str] = None
    declared_subject: Optional[str] = None
    chapters: List[ParsedChapter] = field(default_factory=list)
    duplicate_chapters: List[int] = field(default_factory=list)
    missing_chapter_numbers: List[int] = field(default_factory=list)


_UNIT_RE = re.compile(r"^(?:UNIT|యూనిట్)\s*[0-9IVXLC]+[:.\-\s]+(.+)$", re.IGNORECASE)
_STANDALONE_CHAPTER_RE = re.compile(
    r"^(?:CHAPTER|Chapter|Ch\.?|అధ్యాయం)\s*[-:.]?\s*(\d{1,2})\s*[-:.]?\s*$"
)
_CHAPTER_RE = re.compile(r"^(?:CHAPTER|Chapter|Ch\.?|అధ్యాయం)\s*(\d+)\s*[:.\-\s]+\s*(.+)$", re.IGNORECASE)
_NUM_CHAPTER_RE = re.compile(r"^(\d{1,2})\.\s+([A-Z\u0C00-\u0C7F].+)$")
_SECTION_HEADING_RE = re.compile(r"^(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\s+([A-Za-z\u0C00-\u0C7F].+)$")
_EXERCISE_SECTION_RE = re.compile(
    r"^(?:EXERCISE|Exercise|Improve\s+Your\s+Learning|Do\s+This|Try\s+These|Think\s+and\s+Discuss|"
    r"Questions|Summary|What\s+we\s+have\s+learnt|Activity\s*[-:]?\s*\d+|అభ్యాసం|సారాంశం)\b",
    re.IGNORECASE,
)
_PREAMBLE_NOISE_HDR_RE = re.compile(
    r"^(?:State\s+Song|National\s+Anthem|Pledge|How\s+to\s+use\s+QR\s+Code|Foreword|Preface)\b",
    re.IGNORECASE,
)
_TS_SCHEDULE_ROW_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|Aug/Sept|June/July|Oct/Nov|September|October|November|December)\b",
    re.IGNORECASE,
)
_PAGE_RANGE_ONLY_RE = re.compile(r"^\d{1,4}\s*[-–]\s*\d{1,4}$|^\d{1,4}$")
_OUTCOME_HDR_RE = re.compile(r"^(?:Learning\s*Outcomes?|Objectives?|Students\s+will\s+be\s+able\s+to|అభ్యసన\s*ఫలితాలు)\s*[:\-]?\s*(.*)$", re.IGNORECASE)


def _split_bilingual_title(raw_title: str) -> Tuple[str, Optional[str]]:
    # Split optional Telugu suffix in brackets or pipe e.g. "Quadratic Equations / వర్గ సమీకరణాలు"
    if "/" in raw_title and re.search(r"[\u0C00-\u0C7F]", raw_title):
        parts = [p.strip() for p in raw_title.split("/", 1)]
        if re.search(r"[\u0C00-\u0C7F]", parts[1]):
            return parts[0], parts[1]
    m_paren = re.match(r"^(.+?)\s*\(([\u0C00-\u0C7F][^)]+)\)\s*$", raw_title.strip())
    if m_paren:
        return m_paren.group(1).strip(), m_paren.group(2).strip()
    return raw_title.strip(), None


_FALSE_CHAPTER_HINT_RE = re.compile(
    r"(?:\.indd\b|note\s+that|which\s+of|consider\s+the|what\s+are|suggest\s+a\s+method|if\s+an\s+atom|"
    r"if\s+k\s+and\s+l|formulation\s*:|interpretation\s*:|complete\s+the\s+following|try\s+segregating|"
    r"speed\s*=|lengths\s+of\s+the|left\s+front|list\s+of\s+the|similarly,|ease\s+of\s+use|"
    r"in\s+the\s+following|for\s+the\s+following|shows\s+the|of\s+radius|textbook\b|"
    r"discriminate|diver|train\s+starting|molar\s+mass|frequency\s+width|curved\s+surface\s+area\s+of|"
    r"total\s+surface\s+area\s+of|volume\s+of\s+a\s+(?:cone|sphere|hemisphere)|other\s+causes|"
    r"click\s+on\s+any|list\s+of\s+linked|desired\s+content|qr\s+code|jananee|padyam)",
    re.IGNORECASE,
)

_EXERCISE_VERB_START_RE = re.compile(
    r"^(?:Give|List|State|Identify|Calculate|Find|Explain|Explian|Define|Describe|Compare|Write|"
    r"Draw|Name|Which|Why|How|What|Suggest|Complete|Match|Fill|Choose|Show|Prove|"
    r"Verify|Check|Convert|Represent|Observe|Take|Consider|Suppose|Let|Assume|Read|"
    r"Mention|Distinguish|Collect|Prepare|Hang|Now\s+tilt|Weigh|Divide|Inter\s+change|"
    r"Put\s+|If\s+|During\s+|Briefly\s+|Formula\s+of|Imaging\s+of|Surgical\s+use|Drilling\s+holes|"
    r"Also|Fig\.?|Table|Age|Power\s+shared|A\s+person|A\s+diver|After\s+reading|We\s+represent|"
    r"Speed\s+changes|Direction\s+of|Both\s+direction|Matter\s+consists|Atoms\s+are|All\s+the\s+atoms|"
    r"Compounds\s+are|When\s+atoms|Atomic\s+weights|Stethoscope|Designing\s+of|Rancidity\b|"
    r"Ultrasonic\s+|Quality\b|The\s+(?:space|incident|value|chemical|first|density|electrons|object|sun)|"
    r"Deuterium\b|Water\s+melon|Siri\s+velugulu|Jaya\s+jayahe|Godavari\s+krushnammalu)\b",
    re.IGNORECASE,
)


def _is_plausible_numbered_chapter(ch_num: int, title: str, *, in_exercise_block: bool = False) -> bool:
    if in_exercise_block:
        return False
    t = title.strip()
    if not (1 <= ch_num <= 20):
        return False
    if len(t) < 5 or len(t) > 85 or len(t.split()) > 9:
        return False
    if not (t[0].isupper() or ("\u0C00" <= t[0] <= "\u0C7F")):
        return False
    if t.endswith(("?", ",", ";", ":", "=", "!", ".")):
        return False
    if t.lower().endswith((" of", " the", " is", " are", " to", " on", " in", " for", " with", " and", " or", " at", " from")):
        return False
    if "[ ]" in t or "(AS" in t or "=" in t or _FALSE_CHAPTER_HINT_RE.search(t) or _EXERCISE_VERB_START_RE.match(t):
        return False
    if re.search(r"\b[A-D]\.\s+", t):
        return False
    good = sum(1 for c in t if ("A" <= c <= "Z") or ("a" <= c <= "z") or ("0" <= c <= "9") or c == " " or ("\u0C00" <= c <= "\u0C7F") or c in "-()'&,")
    if (good / max(1, len(t))) < 0.95:
        return False
    return bool(re.search(r"[A-Za-z]{4,}|[\u0C00-\u0C7F]{2,}", t))


def _is_valid_multiline_chapter_title(line: str) -> bool:
    t = " ".join(line.split()).strip()
    t = re.sub(r"(?<=[A-Za-z?])\s*\d{1,3}$", "", t).strip()
    if len(t) < 4 or len(t) > 95 or len(t.split()) > 10:
        return False
    if _PAGE_RANGE_ONLY_RE.match(t):
        return False
    if re.match(r"^\d+[.)]\s+", t) or re.match(r"^\([a-dA-D0-9]+\)", t):
        return False
    if _SECTION_HEADING_RE.match(t) or _EXERCISE_SECTION_RE.match(t):
        return False
    if re.match(r"^(?:CONTENTS|INDEX|APPENDIX|Fig\.?|Table|Theorem|Example|Chapter)\b", t, re.IGNORECASE):
        return False
    if "=" in t or _FALSE_CHAPTER_HINT_RE.search(t):
        return False
    # Reject all-uppercase short codes/acronyms (< 4 letters like 'JTH')
    return bool(re.search(r"[A-Za-z]{4,}|[\u0C00-\u0C7F]{2,}", t))


class CurriculumStructureParser:
    """
    Deterministically parses extracted multi-page curriculum text/tables into
    units, chapters, topics, official learning outcomes (when present), and
    explicit source_page references. Never fabricates missing outcomes or marks.
    """

    @staticmethod
    def parse(pages: List[ExtractedPage]) -> ParsedCurriculumStructure:
        res = ParsedCurriculumStructure()
        current_unit: Optional[str] = None
        last_chapter: Optional[ParsedChapter] = None
        in_outcomes = False
        in_exercise_block = False
        in_toc_block = False
        in_frontmatter_noise = False
        in_ts_index_titles = False
        ts_index_counter = 1
        ts_wrap_buf: Optional[str] = None
        has_explicit_chapter_headers = any(
            _STANDALONE_CHAPTER_RE.match(" ".join(ln.split()).strip())
            or _CHAPTER_RE.match(" ".join(ln.split()).strip())
            or "name of the chapter" in ln.lower()
            or "|" in ln
            for pg in pages
            for ln in (pg.text or "").splitlines()
        )
        pending_chapter_num: Optional[int] = None
        pending_chapter_page: int = 1
        seen_numbers: Dict[int, str] = {}
        seen_chapter_keys: set[Tuple[int, str]] = set()
        seen_titles: set[str] = set()

        def _register_chapter(ch_num: int, raw_title: str, p_num: int, outcomes_list: Optional[List[str]] = None, from_table: bool = False) -> None:
            nonlocal last_chapter, in_outcomes, in_exercise_block
            en_t, te_t = _split_bilingual_title(raw_title.strip())
            if not en_t:
                return
            norm_key = (ch_num, re.sub(r"[^a-z0-9\u0c00-\u0c7f]+", "", en_t.lower()))
            if norm_key in seen_chapter_keys:
                # Re-encountering the exact same chapter from TOC -> Chapter opener: point last_chapter to existing entry
                for existing in res.chapters:
                    if existing.chapter_number == ch_num:
                        last_chapter = existing
                        break
                in_outcomes = False
                in_exercise_block = False
                return
            if ch_num in seen_numbers and seen_numbers[ch_num] != norm_key[1]:
                if ch_num not in res.duplicate_chapters:
                    res.duplicate_chapters.append(ch_num)
            elif en_t.lower() in seen_titles:
                if ch_num not in res.duplicate_chapters:
                    res.duplicate_chapters.append(ch_num)
            seen_numbers[ch_num] = norm_key[1]
            seen_chapter_keys.add(norm_key)
            seen_titles.add(en_t.lower())
            olist = outcomes_list or []
            ch_obj = ParsedChapter(
                unit_name=current_unit,
                chapter_number=ch_num,
                chapter_title=en_t,
                chapter_title_telugu=te_t,
                topic_title=en_t,
                learning_outcomes=olist,
                outcome_source="official_extracted" if olist else "unavailable",
                source_page=p_num,
                raw_column_or_table=from_table,
            )
            res.chapters.append(ch_obj)
            last_chapter = ch_obj
            in_outcomes = False
            in_exercise_block = False

        for page in pages:
            p_num = page.page_number
            in_outcomes = False
            for raw_line in (page.text or "").splitlines():
                line = " ".join(raw_line.split()).strip()
                if not line:
                    continue

                low = line.lower()
                if low in ("contents", "table of contents", "index"):
                    in_toc_block = True
                    in_exercise_block = False
                    in_frontmatter_noise = False
                    in_ts_index_titles = False
                    pending_chapter_num = None
                    continue

                if _PREAMBLE_NOISE_HDR_RE.match(line):
                    in_frontmatter_noise = True
                    in_toc_block = False
                    in_ts_index_titles = False
                    continue

                if in_toc_block and low == "name of the chapter":
                    in_ts_index_titles = True
                    ts_index_counter = 1
                    ts_wrap_buf = None
                    has_explicit_chapter_headers = True
                    continue

                if in_ts_index_titles:
                    if low in ("revision", "glossary", "answers") or _SECTION_HEADING_RE.match(line) or len(line) > 75:
                        in_ts_index_titles = False
                        in_toc_block = False
                        ts_wrap_buf = None
                    elif (
                        _TS_SCHEDULE_ROW_RE.search(line)
                        or "page no" in low
                        or "periods" in low
                        or _PAGE_RANGE_ONLY_RE.match(line)
                    ):
                        continue
                    else:
                        cand_t = f"{ts_wrap_buf} {line}".strip() if ts_wrap_buf else line
                        if cand_t.lower().endswith((" and", " of", " at", " in", " for")) and len(cand_t) < 48:
                            ts_wrap_buf = cand_t
                            continue
                        ts_wrap_buf = None
                        if re.search(r"[A-Za-z]{4,}|[\u0C00-\u0C7F]{2,}", cand_t) and "=" not in cand_t:
                            _register_chapter(ts_index_counter, cand_t, p_num)
                            ts_index_counter += 1
                        continue

                # Resolve pending multi-line `CHAPTER N` header if waiting for its title
                if pending_chapter_num is not None:
                    if _PAGE_RANGE_ONLY_RE.match(line):
                        continue
                    if _is_valid_multiline_chapter_title(line):
                        clean_title = re.sub(r"(?<=[A-Za-z?])\s*\d{1,3}$", "", line).strip()
                        _register_chapter(pending_chapter_num, clean_title, pending_chapter_page)
                        pending_chapter_num = None
                        continue
                    # Do not steal numbered exercises or another Chapter token; allow standalone Chapter N to supersede cleanly
                    if not _STANDALONE_CHAPTER_RE.match(line):
                        pending_chapter_num = None

                # Attach bilingual Telugu subtitle line right after a newly registered chapter header
                if (
                    last_chapter is not None
                    and last_chapter.source_page == p_num
                    and last_chapter.chapter_title_telugu is None
                    and re.search(r"[\u0C00-\u0C7F]", line)
                    and not re.match(r"^(?:అధ్యాయం|యూనిట్|అభ్యాసం)\b", line)
                    and not line.startswith(("-", "*"))
                    and len(line) <= 90
                ):
                    last_chapter.chapter_title_telugu = line
                    continue

                # Check header provenance hints
                if low.startswith("board:"):
                    val = line.split(":", 1)[1].strip().lower()
                    if "ap ssc" in val or "scert" in val:
                        res.declared_board = "ap_ssc"
                    elif "cbse" in val or "ncert" in val:
                        res.declared_board = "cbse"
                    elif "cisce" in val or "icse" in val or "isc" in val:
                        res.declared_board = "cisce"
                    elif "bieap" in val or "intermediate" in val:
                        res.declared_board = "ap_intermediate"
                    continue
                if low.startswith("academic year:") or low.startswith("session:"):
                    m_ay = re.search(r"(20\d{2}-20\d{2})", line)
                    if m_ay:
                        res.declared_academic_year = m_ay.group(1)
                    continue
                if low.startswith("class:") or low.startswith("year:"):
                    m_c = re.search(r"(\d{1,2})", line)
                    if m_c:
                        res.declared_class_or_year = int(m_c.group(1))
                    elif "first year" in low:
                        res.declared_class_or_year = 1
                    elif "second year" in low:
                        res.declared_class_or_year = 2
                    continue
                if low.startswith("stream:"):
                    res.declared_stream = line.split(":", 1)[1].strip()
                    continue
                if low.startswith("subject:"):
                    res.declared_subject = line.split(":", 1)[1].strip()
                    continue

                # Check Unit header
                m_u = _UNIT_RE.match(line)
                if m_u:
                    current_unit = m_u.group(1).strip()
                    in_outcomes = False
                    continue

                # Check pipe-delimited multi-column table row
                if "|" in line:
                    cells = [c.strip() for c in line.strip("|").split("|")]
                    if len(cells) >= 2:
                        m_cell_num = re.fullmatch(
                            r"(?:(?:Chapter|Ch\.?|అధ్యాయం)\s*)?(\d+)",
                            cells[0],
                            flags=re.IGNORECASE,
                        )
                        if m_cell_num:
                            ch_num = int(m_cell_num.group(1))
                            en_t, te_t = _split_bilingual_title(cells[1])
                            outcomes: List[str] = []
                            for extra_cell in cells[2:]:
                                if not extra_cell or extra_cell == "-":
                                    continue
                                if re.fullmatch(r"Page\s+\d+", extra_cell, flags=re.IGNORECASE):
                                    continue
                                if te_t is None and re.search(r"[\u0C00-\u0C7F]", extra_cell) and not re.search(r"అధ్యాయం|ఫలితాలు", extra_cell):
                                    te_t = extra_cell
                                    continue
                                outcomes.extend(o.strip() for o in extra_cell.split(";") if o.strip())
                            has_explicit_chapter_headers = True
                            _register_chapter(ch_num, en_t, p_num, outcomes_list=outcomes, from_table=True)
                            if te_t and last_chapter is not None:
                                last_chapter.chapter_title_telugu = te_t
                            continue

                # Check standalone multi-line chapter header (`CHAPTER 7` / `Chapter 1`)
                m_stand = _STANDALONE_CHAPTER_RE.match(line)
                if m_stand:
                    ch_n = int(m_stand.group(1))
                    if 1 <= ch_n <= 30:
                        has_explicit_chapter_headers = True
                        pending_chapter_num = ch_n
                        pending_chapter_page = p_num
                        in_exercise_block = False
                        continue

                # Track section headings & exercise blocks cleanly so exercise items cannot mimic chapters
                if _EXERCISE_SECTION_RE.match(line):
                    in_exercise_block = True
                    in_outcomes = False
                    in_toc_block = False
                    continue

                if _SECTION_HEADING_RE.match(line) and len(line) <= 120 and "=" not in line:
                    in_exercise_block = False
                    in_toc_block = False
                    in_frontmatter_noise = False
                    continue

                # Check inline explicit Chapter line (`Chapter N: Title`)
                m_ch = _CHAPTER_RE.match(line)
                if m_ch:
                    tail_ch = re.sub(r"(?<=[A-Za-z?])\s*\d{1,3}$", "", m_ch.group(2).strip()).strip()
                    # Reject inline prose / false headers like `Chapter 3 is ...` or tiny 3-char OCR fragments (`JTH`)
                    if (
                        not re.match(r"^(?:is|was|are|we|you|can|chapter\s+\d+|appendix\b)\b", tail_ch, re.IGNORECASE)
                        and not re.match(r"^\d+[.)]\s", tail_ch)
                        and bool(re.search(r"[A-Za-z]{4,}|[\u0C00-\u0C7F]{2,}", tail_ch))
                    ):
                        has_explicit_chapter_headers = True
                        in_toc_block = False
                        in_frontmatter_noise = False
                        _register_chapter(int(m_ch.group(1)), tail_ch, p_num)
                        continue

                # Bare numbered headings (`1. Topic Name`) only when NOT in frontmatter/exercise
                # and when the document hasn't already established explicit chapter headers (outside TOC)
                if (in_toc_block or not has_explicit_chapter_headers) and not in_exercise_block and not in_frontmatter_noise:
                    m_num = _NUM_CHAPTER_RE.match(line)
                    if m_num and _is_plausible_numbered_chapter(
                        int(m_num.group(1)), m_num.group(2), in_exercise_block=in_exercise_block
                    ):
                        _register_chapter(int(m_num.group(1)), m_num.group(2), p_num)
                        continue

                # Check Learning Outcomes block or bullet under current chapter
                m_oh = _OUTCOME_HDR_RE.match(line)
                if m_oh and last_chapter is not None:
                    in_outcomes = True
                    tail = m_oh.group(1).strip()
                    if tail:
                        last_chapter.learning_outcomes.append(tail)
                        last_chapter.outcome_source = "official_extracted"
                    continue

                if (in_outcomes or line.startswith("- ") or line.startswith("* ")) and last_chapter is not None:
                    cleaned_b = line.lstrip("-* ").strip()
                    if cleaned_b and len(cleaned_b) >= 4:
                        last_chapter.learning_outcomes.append(cleaned_b)
                        last_chapter.outcome_source = "official_extracted"

        if seen_numbers:
            max_n = max(seen_numbers.keys())
            res.missing_chapter_numbers = [n for n in range(1, max_n + 1) if n not in seen_numbers]
        return res


# ============================================================================
# 7. CurriculumValidationService
# ============================================================================


@dataclass
class ValidationReport:
    passed_structural_checks: bool
    recommended_status: str  # "awaiting_verification" | "rejected"
    confidence_pct: int
    blocking_issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checks: Dict[str, bool] = field(default_factory=dict)


class CurriculumValidationService:
    """
    Validates board/year/class provenance, chapter integrity, duplicates, missing pages,
    and OCR uncertainty. Never auto-promotes unverified content to `verified_official`.
    """

    @staticmethod
    def validate(
        *,
        expected_board: str,
        expected_year: str,
        expected_class_or_year: int,
        expected_stream: Optional[str],
        source_url: str,
        extraction: TextExtractionResult,
        parsed: ParsedCurriculumStructure,
        duplicate_checksum_doc_id: Optional[str] = None,
    ) -> ValidationReport:
        blocking: List[str] = []
        warnings: List[str] = []
        checks: Dict[str, bool] = {}

        is_off = OfficialSourceDiscovery.is_official_portal_url(expected_board, source_url)
        checks["official_domain"] = is_off
        if not is_off:
            blocking.append("unverified_non_official_source_domain")

        if duplicate_checksum_doc_id:
            blocking.append(f"duplicate_document_checksum:{duplicate_checksum_doc_id}")
        checks["non_duplicate_checksum"] = not bool(duplicate_checksum_doc_id)

        if not extraction.ok or not extraction.pages:
            blocking.append(extraction.error or "extraction_failed")
        checks["extraction_ok"] = bool(extraction.ok and extraction.pages)

        if parsed.declared_board and parsed.declared_board != expected_board:
            blocking.append(f"board_mismatch:declared={parsed.declared_board},expected={expected_board}")
        checks["board_match"] = not (parsed.declared_board and parsed.declared_board != expected_board)

        if parsed.declared_academic_year and parsed.declared_academic_year != expected_year:
            blocking.append(f"academic_year_mismatch:declared={parsed.declared_academic_year},expected={expected_year}")
        checks["academic_year_match"] = not (parsed.declared_academic_year and parsed.declared_academic_year != expected_year)

        if parsed.declared_class_or_year is not None and parsed.declared_class_or_year != expected_class_or_year:
            blocking.append(f"class_mismatch:declared={parsed.declared_class_or_year},expected={expected_class_or_year}")
        checks["class_match"] = not (parsed.declared_class_or_year is not None and parsed.declared_class_or_year != expected_class_or_year)

        if not parsed.chapters:
            blocking.append("no_chapters_extracted")
        checks["has_chapters"] = len(parsed.chapters) > 0

        checks["no_missing_pages"] = len(extraction.missing_pages) == 0
        if extraction.missing_pages:
            warnings.append(f"missing_or_empty_pages:{extraction.missing_pages}")

        checks["no_duplicate_chapters"] = len(parsed.duplicate_chapters) == 0
        if parsed.duplicate_chapters:
            warnings.append(f"duplicate_chapter_numbers:{parsed.duplicate_chapters}")

        checks["no_chapter_number_gaps"] = len(parsed.missing_chapter_numbers) == 0
        if parsed.missing_chapter_numbers:
            warnings.append(f"missing_chapter_numbers:{parsed.missing_chapter_numbers}")

        checks["source_page_traceability"] = all(c.source_page >= 1 for c in parsed.chapters)
        checks["ocr_confident"] = not extraction.ocr_uncertain
        if extraction.ocr_uncertain:
            warnings.append("ocr_uncertainty_detected_requires_human_review")

        checks["legacy_telugu_font_absent"] = not extraction.legacy_telugu_font_detected
        if extraction.legacy_telugu_font_detected:
            warnings.append("legacy_telugu_font_requires_ocr_review")

        # Deterministic confidence calculation (0..100)
        score = 100
        if blocking:
            score = min(score, 20)
        if extraction.missing_pages:
            score -= min(25, 10 * len(extraction.missing_pages))
        if parsed.duplicate_chapters:
            score -= 15
        if parsed.missing_chapter_numbers:
            score -= 15
        if extraction.ocr_uncertain:
            score -= 25
        elif extraction.legacy_telugu_font_detected:
            score -= 15
        score = max(0, min(100, score))

        passed = len(blocking) == 0
        return ValidationReport(
            passed_structural_checks=passed,
            recommended_status="awaiting_verification" if passed else "rejected",
            confidence_pct=score,
            blocking_issues=blocking,
            warnings=warnings,
            checks=checks,
        )


# ============================================================================
# 8. CurriculumVersionDiffService
# ============================================================================


class CurriculumVersionDiffService:
    """Compute immutable structural diff reports between two CurriculumDocument versions."""

    @staticmethod
    async def compute_and_store_diff(
        session: AsyncSession,
        *,
        from_document_id: str,
        to_document_id: str,
    ) -> Dict[str, Any]:
        doc_from = await session.get(CurriculumDocument, from_document_id)
        doc_to = await session.get(CurriculumDocument, to_document_id)
        if doc_from is None or doc_to is None:
            raise ValueError("Source or target curriculum document not found.")

        entries_from = (
            await session.execute(
                select(CurriculumEntry)
                .where(CurriculumEntry.document_id == from_document_id)
                .order_by(CurriculumEntry.chapter_number)
            )
        ).scalars().all()
        entries_to = (
            await session.execute(
                select(CurriculumEntry)
                .where(CurriculumEntry.document_id == to_document_id)
                .order_by(CurriculumEntry.chapter_number)
            )
        ).scalars().all()

        by_num_from = {e.chapter_number: e for e in entries_from}
        by_num_to = {e.chapter_number: e for e in entries_to}
        titles_from_low = {e.chapter_title.strip().lower(): e for e in entries_from}
        titles_to_low = {e.chapter_title.strip().lower(): e for e in entries_to}

        added: List[Dict[str, Any]] = []
        removed: List[Dict[str, Any]] = []
        renamed: List[Dict[str, Any]] = []
        reordered_units: List[Dict[str, Any]] = []
        modified_outcomes: List[Dict[str, Any]] = []

        for num, e_to in by_num_to.items():
            e_from = by_num_from.get(num)
            if e_from is None:
                if e_to.chapter_title.strip().lower() not in titles_from_low:
                    added.append({"chapter_number": num, "chapter_title": e_to.chapter_title, "unit_name": e_to.unit_name})
            else:
                if e_from.chapter_title.strip().lower() != e_to.chapter_title.strip().lower():
                    renamed.append({
                        "chapter_number": num,
                        "from_title": e_from.chapter_title,
                        "to_title": e_to.chapter_title,
                    })
                if (e_from.unit_name or "") != (e_to.unit_name or ""):
                    reordered_units.append({
                        "chapter_number": num,
                        "chapter_title": e_to.chapter_title,
                        "from_unit": e_from.unit_name,
                        "to_unit": e_to.unit_name,
                    })
                if (e_from.learning_outcomes_json or "[]") != (e_to.learning_outcomes_json or "[]"):
                    modified_outcomes.append({
                        "chapter_number": num,
                        "chapter_title": e_to.chapter_title,
                    })

        for num, e_from in by_num_from.items():
            if num not in by_num_to and e_from.chapter_title.strip().lower() not in titles_to_low:
                removed.append({"chapter_number": num, "chapter_title": e_from.chapter_title, "unit_name": e_from.unit_name})

        subject_changes: List[Dict[str, Any]] = []
        if (doc_from.subject_name != doc_to.subject_name) or ((doc_from.stream_code or "") != (doc_to.stream_code or "")):
            subject_changes.append({
                "from_subject": doc_from.subject_name,
                "to_subject": doc_to.subject_name,
                "from_stream": doc_from.stream_code,
                "to_stream": doc_to.stream_code,
            })

        diff_summary = {
            "board_code": doc_to.board_code,
            "from_academic_year": doc_from.academic_year,
            "to_academic_year": doc_to.academic_year,
            "added_chapters": added,
            "removed_chapters": removed,
            "renamed_chapters": renamed,
            "reordered_units": reordered_units,
            "modified_learning_outcomes": modified_outcomes,
            "changed_subject_combinations": subject_changes,
            "has_changes": bool(added or removed or renamed or reordered_units or modified_outcomes or subject_changes),
        }

        diff_row = CurriculumVersionDiff(
            id=f"cdiff_{uuid.uuid4().hex[:12]}",
            board_code=doc_to.board_code,
            from_academic_year=doc_from.academic_year,
            to_academic_year=doc_to.academic_year,
            grade_num=doc_to.grade_num,
            stream_code=doc_to.stream_code,
            subject_name=doc_to.subject_name,
            from_document_id=from_document_id,
            to_document_id=to_document_id,
            diff_summary_json=json.dumps(diff_summary, separators=(",", ":")),
        )
        session.add(diff_row)
        await session.flush()
        return {"diff_id": diff_row.id, **diff_summary}


# ============================================================================
# 9. CurriculumIngestionOrchestrator & Coverage Reporting
# ============================================================================


class CurriculumIngestionOrchestrator:
    """
    Coordinates official document discovery, download/checksum, extraction, parsing,
    validation, awaiting_verification queuing, explicit verification promotion,
    superseded linking, and student-safe coverage queries.
    """

    @staticmethod
    async def ingest_document(
        session: AsyncSession,
        *,
        board_code: str,
        academic_year: str,
        class_or_year: int,
        subject_name: str,
        document_title: str,
        source_url: str,
        stream_code: Optional[str] = None,
        medium: str = "en-IN",
        publication_date: Optional[str] = None,
        raw_bytes: Optional[bytes] = None,
        content_type: Optional[str] = None,
        fetcher: Optional[AsyncBytesFetcher] = None,
        ocr_adapter: Optional[OCRAdapter] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Execute controlled document ingestion up to `awaiting_verification` or `rejected`.
        NEVER auto-promotes directly to `verified_official`.
        """
        await sync_official_curriculum_registry(session)
        ref_now = now or datetime.now(timezone.utc)
        if board_code not in BOARD_REGISTRY:
            raise ValueError(f"Unsupported board '{board_code}'.")
        b_meta = BOARD_REGISTRY[board_code]
        pathway, _pw_lbl = derive_board_pathway(board_code, class_or_year)
        cls_lbl = format_class_label(board_code, class_or_year)
        is_off = OfficialSourceDiscovery.is_official_portal_url(board_code, source_url)

        doc_id = f"cdoc_{uuid.uuid4().hex[:12]}"
        ing_id = f"ing_{uuid.uuid4().hex[:12]}"

        # Determine next version number safely for this (board, year, grade, subject)
        prior_docs = (
            await session.execute(
                select(CurriculumDocument)
                .where(
                    CurriculumDocument.board_code == board_code,
                    CurriculumDocument.academic_year == academic_year,
                    CurriculumDocument.grade_num == class_or_year,
                    CurriculumDocument.subject_name == subject_name,
                )
                .order_by(desc(CurriculumDocument.version))
            )
        ).scalars().all()
        next_ver = (prior_docs[0].version + 1) if prior_docs else 1

        dl = await CurriculumDocumentDownloader.retrieve_and_fingerprint(
            session,
            board_code=board_code,
            academic_year=academic_year,
            source_url=source_url,
            raw_bytes=raw_bytes,
            content_type=content_type,
            fetcher=fetcher,
            now=ref_now,
        )

        if not dl.ok:
            doc = CurriculumDocument(
                id=doc_id,
                board_code=board_code,
                board_name=b_meta["board_name"],
                jurisdiction=b_meta["jurisdiction"],
                pathway=pathway,
                academic_year=academic_year,
                class_or_year_label=cls_lbl,
                grade_num=class_or_year,
                stream_code=stream_code,
                subject_name=subject_name,
                medium=medium,
                document_title=document_title[:220],
                official_url=source_url[:300],
                publication_date=publication_date,
                verification_status="pending_verification" if is_off else "third_party_discovery_unverified",
                lifecycle_status="awaiting_verification",
                version=next_ver,
                ingested_at=ref_now,
            )
            session.add(doc)
            rec = CurriculumIngestionRecord(
                id=ing_id,
                document_id=doc_id,
                board_code=board_code,
                academic_year=academic_year,
                grade_num=class_or_year,
                stream_code=stream_code,
                subject_name=subject_name,
                medium=medium,
                official_url=source_url[:300],
                document_title=document_title[:220],
                document_format="unknown",
                ingestion_status="rejected",
                is_official_domain=1 if is_off else 0,
                error_summary=_sanitize_error_msg(dl.error),
                retrieved_at=ref_now,
            )
            session.add(rec)
            await session.flush()
            return {
                "document_id": doc_id,
                "ingestion_id": ing_id,
                "ingestion_status": "rejected",
                "verification_status": doc.verification_status,
                "error": rec.error_summary,
                "extracted_entries": 0,
            }

        doc_fmt = DocumentFormatDetector.detect(
            dl.content_bytes, content_type=dl.content_type, source_url=source_url
        )
        extraction = await PDFTextExtractor.extract(
            dl.content_bytes,
            document_format=doc_fmt,
            language_hint=medium if medium in ("en-IN", "te-IN") else "en-IN",
            ocr_adapter=ocr_adapter,
        )
        parsed = (
            CurriculumStructureParser.parse(extraction.pages)
            if extraction.ok
            else ParsedCurriculumStructure()
        )
        val = CurriculumValidationService.validate(
            expected_board=board_code,
            expected_year=academic_year,
            expected_class_or_year=class_or_year,
            expected_stream=stream_code,
            source_url=source_url,
            extraction=extraction,
            parsed=parsed,
            duplicate_checksum_doc_id=dl.duplicate_document_id,
        )

        doc_verif = "pending_verification" if is_off else "third_party_discovery_unverified"
        doc = CurriculumDocument(
            id=doc_id,
            board_code=board_code,
            board_name=b_meta["board_name"],
            jurisdiction=b_meta["jurisdiction"],
            pathway=pathway,
            academic_year=academic_year,
            class_or_year_label=cls_lbl,
            grade_num=class_or_year,
            stream_code=stream_code,
            subject_name=subject_name,
            medium=medium,
            document_title=document_title[:220],
            official_url=source_url[:300],
            publication_date=publication_date,
            verification_status=doc_verif,
            lifecycle_status="awaiting_verification",
            version=next_ver,
            ingested_at=ref_now,
        )
        session.add(doc)
        await session.flush()

        # Store structured entries & textbook passages tagged awaiting_verification / pending_verification
        created_entries = 0
        created_passages = 0
        chapter_entry_ids: Dict[int, str] = {}
        if val.passed_structural_checks:
            from backend.app.services.textbook_knowledge_service import (
                StructuredTextbookExtractor,
                board_to_state_code,
            )

            for ch in parsed.chapters:
                ent_id = f"cent_{uuid.uuid4().hex[:12]}"
                chapter_entry_ids[ch.chapter_number] = ent_id
                session.add(
                    CurriculumEntry(
                        id=ent_id,
                        document_id=doc_id,
                        board_code=board_code,
                        academic_year=academic_year,
                        grade_num=class_or_year,
                        pathway=pathway,
                        stream_code=stream_code,
                        subject_name=subject_name,
                        subject_aliases_json=json.dumps([subject_name.lower()]),
                        medium=medium,
                        unit_name=ch.unit_name,
                        chapter_number=ch.chapter_number,
                        chapter_title=ch.chapter_title[:180],
                        chapter_title_telugu=ch.chapter_title_telugu[:180] if ch.chapter_title_telugu else None,
                        topic_title=ch.topic_title[:180],
                        topic_aliases_json=json.dumps(
                            [x for x in [ch.topic_title.lower(), (ch.chapter_title_telugu or "").lower()] if x]
                        ),
                        learning_outcomes_json=json.dumps(ch.learning_outcomes),
                        verified_formulas_json=None,
                        verification_status="pending_verification",
                        metadata_json=json.dumps(
                            {
                                "source_page": ch.source_page,
                                "outcome_source": ch.outcome_source,
                                "from_table": ch.raw_column_or_table,
                                "ingestion_record_id": ing_id,
                            },
                            separators=(",", ":"),
                        ),
                    )
                )
                created_entries += 1

            state_c = board_to_state_code(board_code)
            structured_passages = StructuredTextbookExtractor.extract_passages(
                pages=extraction.pages,
                fallback_chapters=parsed.chapters,
            )
            for sp in structured_passages:
                session.add(
                    TextbookPassage(
                        id=f"tbp_{uuid.uuid4().hex[:12]}",
                        document_id=doc_id,
                        entry_id=chapter_entry_ids.get(sp.chapter_number),
                        state_code=state_c,
                        board_code=board_code,
                        academic_year=academic_year,
                        grade_num=class_or_year,
                        stream_code=stream_code,
                        subject_name=subject_name,
                        medium=medium,
                        chapter_number=sp.chapter_number,
                        chapter_title=sp.chapter_title,
                        chapter_title_telugu=sp.chapter_title_telugu,
                        section_heading=sp.section_heading,
                        content_type=sp.content_type,
                        passage_text=sp.passage_text,
                        keywords_text=sp.keywords_text,
                        page_number=sp.page_number,
                        extraction_confidence_pct=val.confidence_pct,
                        verification_status="awaiting_verification",
                        source_checksum_sha256=dl.checksum_sha256,
                        metadata_json=json.dumps(
                            {
                                "official_url": source_url[:300],
                                "ingestion_record_id": ing_id,
                                "ocr_used": bool(extraction.ocr_used),
                            },
                            separators=(",", ":"),
                        ),
                    )
                )
                created_passages += 1

        val_report_dict = {
            "passed": val.passed_structural_checks,
            "confidence_pct": val.confidence_pct,
            "blocking_issues": val.blocking_issues,
            "warnings": val.warnings,
            "checks": val.checks,
            "missing_pages": extraction.missing_pages,
            "missing_chapter_numbers": parsed.missing_chapter_numbers,
            "duplicate_chapters": parsed.duplicate_chapters,
            "legacy_telugu_font_detected": extraction.legacy_telugu_font_detected,
            "legacy_font_names": extraction.legacy_font_names[:10],
            "ocr_recommended_pages": extraction.ocr_recommended_pages[:30],
        }
        rec = CurriculumIngestionRecord(
            id=ing_id,
            document_id=doc_id,
            board_code=board_code,
            academic_year=academic_year,
            grade_num=class_or_year,
            stream_code=stream_code,
            subject_name=subject_name,
            medium=medium,
            official_url=source_url[:300],
            document_title=document_title[:220],
            document_format=doc_fmt,
            checksum_sha256=dl.checksum_sha256,
            ingestion_status=val.recommended_status,
            is_official_domain=1 if is_off else 0,
            page_count=len(extraction.pages),
            extracted_entry_count=created_entries,
            extraction_confidence_pct=val.confidence_pct,
            ocr_used=1 if extraction.ocr_used else 0,
            ocr_uncertain=1 if extraction.ocr_uncertain else 0,
            validation_report_json=json.dumps(val_report_dict, separators=(",", ":")),
            error_summary=_sanitize_error_msg("; ".join(val.blocking_issues)) if val.blocking_issues else None,
            retrieved_at=dl.retrieved_at or ref_now,
        )
        session.add(rec)
        await session.flush()

        return {
            "document_id": doc_id,
            "ingestion_id": ing_id,
            "document_format": doc_fmt,
            "checksum_sha256": dl.checksum_sha256,
            "ingestion_status": rec.ingestion_status,
            "verification_status": doc.verification_status,
            "extracted_entries": created_entries,
            "extracted_passages": created_passages,
            "page_count": len(extraction.pages),
            "validation": val_report_dict,
        }

    @staticmethod
    async def verify_and_promote_document(
        session: AsyncSession,
        *,
        document_id: str,
        action: str,  # "verify" | "reject"
        reviewer: str = "admin_reviewer",
        force_override_warnings: bool = False,
        reason: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Explicit verification gate promoting `awaiting_verification` -> `verified_official`
        (and superseding prior current docs for the same board/class/year/subject cleanly)
        OR transitioning to `rejected`. Never allows non-official domains to be verified.
        """
        ref_now = now or datetime.now(timezone.utc)
        doc = await session.get(CurriculumDocument, document_id)
        if doc is None:
            raise ValueError("Curriculum document not found.")

        rec = (
            await session.execute(
                select(CurriculumIngestionRecord)
                .where(CurriculumIngestionRecord.document_id == document_id)
                .order_by(desc(CurriculumIngestionRecord.created_at))
                .limit(1)
            )
        ).scalar_one_or_none()

        if action == "reject":
            doc.verification_status = "pending_verification" if doc.verification_status != "third_party_discovery_unverified" else "third_party_discovery_unverified"
            doc.lifecycle_status = "awaiting_verification"
            if rec is not None:
                rec.ingestion_status = "rejected"
                rec.error_summary = _sanitize_error_msg(reason or "rejected_by_reviewer")
                rec.verified_by = reviewer[:80]
                rec.verified_at = ref_now
            entries = (
                await session.execute(select(CurriculumEntry).where(CurriculumEntry.document_id == document_id))
            ).scalars().all()
            for e in entries:
                e.verification_status = "pending_verification"
            passages = (
                await session.execute(select(TextbookPassage).where(TextbookPassage.document_id == document_id))
            ).scalars().all()
            for p in passages:
                p.verification_status = "rejected"
            await session.flush()
            return {"document_id": doc.id, "ingestion_status": "rejected", "verification_status": doc.verification_status}

        if action != "verify":
            raise ValueError("Action must be 'verify' or 'reject'.")

        if not OfficialSourceDiscovery.is_official_portal_url(doc.board_code, doc.official_url):
            raise ValueError("Cannot promote non-official URL to verified_official.")

        if rec is not None:
            if rec.ingestion_status == "rejected":
                raise ValueError("Cannot verify a rejected ingestion record with blocking structural errors.")
            if rec.ocr_uncertain == 1 and not force_override_warnings:
                raise ValueError("OCR uncertainty flagged; explicit warning override required to promote.")
            val_rep = json.loads(rec.validation_report_json or "{}") if rec.validation_report_json else {}
            if (val_rep.get("warnings") or []) and rec.extraction_confidence_pct < 75 and not force_override_warnings:
                raise ValueError("Low extraction confidence with warnings requires explicit override.")

        # Supersede prior `current` docs for exact same (board, year, grade, stream, subject) without deleting history
        prior_currents = (
            await session.execute(
                select(CurriculumDocument).where(
                    CurriculumDocument.id != doc.id,
                    CurriculumDocument.board_code == doc.board_code,
                    CurriculumDocument.academic_year == doc.academic_year,
                    CurriculumDocument.grade_num == doc.grade_num,
                    CurriculumDocument.subject_name == doc.subject_name,
                    CurriculumDocument.lifecycle_status == "current",
                )
            )
        ).scalars().all()
        superseded_ids: List[str] = []
        for old_doc in prior_currents:
            old_doc.lifecycle_status = "superseded"
            superseded_ids.append(old_doc.id)
            old_recs = (
                await session.execute(
                    select(CurriculumIngestionRecord).where(
                        CurriculumIngestionRecord.document_id == old_doc.id,
                        CurriculumIngestionRecord.ingestion_status == "verified_official",
                    )
                )
            ).scalars().all()
            for orec in old_recs:
                orec.ingestion_status = "superseded"
            old_passages = (
                await session.execute(select(TextbookPassage).where(TextbookPassage.document_id == old_doc.id))
            ).scalars().all()
            for op in old_passages:
                op.verification_status = "superseded"

        doc.verification_status = "verified_official"
        doc.lifecycle_status = "current"
        if rec is not None:
            rec.ingestion_status = "verified_official"
            rec.verified_by = reviewer[:80]
            rec.verified_at = ref_now
            if superseded_ids:
                rec.superseded_document_id = superseded_ids[0]

        entries = (
            await session.execute(select(CurriculumEntry).where(CurriculumEntry.document_id == document_id))
        ).scalars().all()
        for e in entries:
            e.verification_status = "verified_official"

        passages = (
            await session.execute(select(TextbookPassage).where(TextbookPassage.document_id == document_id))
        ).scalars().all()
        for p in passages:
            p.verification_status = "verified_official"

        await session.flush()
        return {
            "document_id": doc.id,
            "ingestion_status": "verified_official",
            "verification_status": "verified_official",
            "lifecycle_status": "current",
            "superseded_document_ids": superseded_ids,
            "promoted_entries": len(entries),
            "promoted_passages": len(passages),
        }

    @staticmethod
    async def ingest_large_document_streamed(
        session: AsyncSession,
        *,
        board_code: str,
        academic_year: str,
        class_or_year: int,
        subject_name: str,
        document_title: str,
        source_url: str,
        stream_fetcher: AsyncStreamChunkFetcher,
        stream_code: Optional[str] = None,
        medium: str = "en-IN",
        publication_date: Optional[str] = None,
        work_dir: Optional[str] = None,
        resume_state: Optional[StreamDownloadState] = None,
        config: Optional[LargePDFStreamConfig] = None,
        ocr_adapter: Optional[OCRAdapter] = None,
        cleanup_on_complete: bool = True,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Phase AC4 — Bounded streaming ingestion for official >25 MB PDFs without increasing global MAX_DOCUMENT_BYTES.
        Preserves SHA-256 checksum integrity, duplicate blocking, partial download resume checkpoints,
        memory-bounded chunked extraction, and strict `awaiting_verification` governance.
        """
        await sync_official_curriculum_registry(session)
        ref_now = now or datetime.now(timezone.utc)
        if board_code not in BOARD_REGISTRY:
            raise ValueError(f"Unsupported board '{board_code}'.")
        b_meta = BOARD_REGISTRY[board_code]
        pathway, _pw_lbl = derive_board_pathway(board_code, class_or_year)
        cls_lbl = format_class_label(board_code, class_or_year)
        is_off = OfficialSourceDiscovery.is_official_portal_url(board_code, source_url)

        prior_docs = (
            await session.execute(
                select(CurriculumDocument)
                .where(
                    CurriculumDocument.board_code == board_code,
                    CurriculumDocument.academic_year == academic_year,
                    CurriculumDocument.grade_num == class_or_year,
                    CurriculumDocument.subject_name == subject_name,
                )
                .order_by(desc(CurriculumDocument.version))
            )
        ).scalars().all()
        next_ver = (prior_docs[0].version + 1) if prior_docs else 1

        dl, stream_state = await BoundedStreamingPDFDownloader.stream_to_tempfile(
            session,
            board_code=board_code,
            academic_year=academic_year,
            source_url=source_url,
            stream_fetcher=stream_fetcher,
            work_dir=work_dir,
            resume_state=resume_state,
            config=config,
            now=ref_now,
        )

        if not dl.ok:
            # Return partial recovery checkpoint cleanly without creating a fake verified document
            return {
                "document_id": None,
                "ingestion_id": None,
                "ingestion_status": "interrupted_partial" if stream_state.bytes_downloaded > 0 else "rejected",
                "verification_status": "pending_verification" if is_off else "third_party_discovery_unverified",
                "error": _sanitize_error_msg(dl.error),
                "stream_state": stream_state,
                "extracted_entries": 0,
                "extracted_passages": 0,
            }

        doc_id = f"cdoc_{uuid.uuid4().hex[:12]}"
        ing_id = f"ing_{uuid.uuid4().hex[:12]}"

        try:
            extraction, extract_checkpoint = await PDFTextExtractor.extract_from_file_chunked(
                stream_state.part_file_path,
                language_hint=medium if medium in ("en-IN", "te-IN") else "en-IN",
                ocr_adapter=ocr_adapter,
            )
            parsed = (
                CurriculumStructureParser.parse(extraction.pages)
                if extraction.ok
                else ParsedCurriculumStructure()
            )
            val = CurriculumValidationService.validate(
                expected_board=board_code,
                expected_year=academic_year,
                expected_class_or_year=class_or_year,
                expected_stream=stream_code,
                source_url=source_url,
                extraction=extraction,
                parsed=parsed,
                duplicate_checksum_doc_id=dl.duplicate_document_id,
            )

            doc_verif = "pending_verification" if is_off else "third_party_discovery_unverified"
            doc = CurriculumDocument(
                id=doc_id,
                board_code=board_code,
                board_name=b_meta["board_name"],
                jurisdiction=b_meta["jurisdiction"],
                pathway=pathway,
                academic_year=academic_year,
                class_or_year_label=cls_lbl,
                grade_num=class_or_year,
                stream_code=stream_code,
                subject_name=subject_name,
                medium=medium,
                document_title=document_title[:220],
                official_url=source_url[:300],
                publication_date=publication_date,
                verification_status=doc_verif,
                lifecycle_status="awaiting_verification",
                version=next_ver,
                ingested_at=ref_now,
            )
            session.add(doc)
            await session.flush()

            created_entries = 0
            created_passages = 0
            chapter_entry_ids: Dict[int, str] = {}
            if val.passed_structural_checks:
                from backend.app.services.textbook_knowledge_service import (
                    StructuredTextbookExtractor,
                    board_to_state_code,
                )

                for ch in parsed.chapters:
                    ent_id = f"cent_{uuid.uuid4().hex[:12]}"
                    chapter_entry_ids[ch.chapter_number] = ent_id
                    session.add(
                        CurriculumEntry(
                            id=ent_id,
                            document_id=doc_id,
                            board_code=board_code,
                            academic_year=academic_year,
                            grade_num=class_or_year,
                            pathway=pathway,
                            stream_code=stream_code,
                            subject_name=subject_name,
                            subject_aliases_json=json.dumps([subject_name.lower()]),
                            medium=medium,
                            unit_name=ch.unit_name,
                            chapter_number=ch.chapter_number,
                            chapter_title=ch.chapter_title[:180],
                            chapter_title_telugu=ch.chapter_title_telugu[:180] if ch.chapter_title_telugu else None,
                            topic_title=ch.topic_title[:180],
                            topic_aliases_json=json.dumps(
                                [x for x in [ch.topic_title.lower(), (ch.chapter_title_telugu or "").lower()] if x]
                            ),
                            learning_outcomes_json=json.dumps(ch.learning_outcomes),
                            verified_formulas_json=None,
                            verification_status="pending_verification",
                            metadata_json=json.dumps(
                                {
                                    "source_page": ch.source_page,
                                    "outcome_source": ch.outcome_source,
                                    "from_table": ch.raw_column_or_table,
                                    "ingestion_record_id": ing_id,
                                    "streamed_large_pdf": True,
                                },
                                separators=(",", ":"),
                            ),
                        )
                    )
                    created_entries += 1

                state_c = board_to_state_code(board_code)
                structured_passages = StructuredTextbookExtractor.extract_passages(
                    pages=extraction.pages,
                    fallback_chapters=parsed.chapters,
                )
                for sp in structured_passages:
                    session.add(
                        TextbookPassage(
                            id=f"tbp_{uuid.uuid4().hex[:12]}",
                            document_id=doc_id,
                            entry_id=chapter_entry_ids.get(sp.chapter_number),
                            state_code=state_c,
                            board_code=board_code,
                            academic_year=academic_year,
                            grade_num=class_or_year,
                            stream_code=stream_code,
                            subject_name=subject_name,
                            medium=medium,
                            chapter_number=sp.chapter_number,
                            chapter_title=sp.chapter_title,
                            chapter_title_telugu=sp.chapter_title_telugu,
                            section_heading=sp.section_heading,
                            content_type=sp.content_type,
                            passage_text=sp.passage_text,
                            keywords_text=sp.keywords_text,
                            page_number=sp.page_number,
                            extraction_confidence_pct=val.confidence_pct,
                            verification_status="awaiting_verification",
                            source_checksum_sha256=dl.checksum_sha256,
                            metadata_json=json.dumps(
                                {
                                    "official_url": source_url[:300],
                                    "ingestion_record_id": ing_id,
                                    "ocr_used": bool(extraction.ocr_used),
                                    "streamed_large_pdf": True,
                                },
                                separators=(",", ":"),
                            ),
                        )
                    )
                    created_passages += 1

            val_report_dict = {
                "passed": val.passed_structural_checks,
                "confidence_pct": val.confidence_pct,
                "blocking_issues": val.blocking_issues,
                "warnings": val.warnings,
                "checks": val.checks,
                "missing_pages": extraction.missing_pages,
                "missing_chapter_numbers": parsed.missing_chapter_numbers,
                "duplicate_chapters": parsed.duplicate_chapters,
                "legacy_telugu_font_detected": extraction.legacy_telugu_font_detected,
                "legacy_font_names": extraction.legacy_font_names[:10],
                "ocr_recommended_pages": extraction.ocr_recommended_pages[:30],
                "streamed_bytes": stream_state.bytes_downloaded,
                "extract_checkpoint": extract_checkpoint,
            }
            rec = CurriculumIngestionRecord(
                id=ing_id,
                document_id=doc_id,
                board_code=board_code,
                academic_year=academic_year,
                grade_num=class_or_year,
                stream_code=stream_code,
                subject_name=subject_name,
                medium=medium,
                official_url=source_url[:300],
                document_title=document_title[:220],
                document_format="pdf",
                checksum_sha256=dl.checksum_sha256,
                ingestion_status=val.recommended_status,
                is_official_domain=1 if is_off else 0,
                page_count=len(extraction.pages),
                extracted_entry_count=created_entries,
                extraction_confidence_pct=val.confidence_pct,
                ocr_used=1 if extraction.ocr_used else 0,
                ocr_uncertain=1 if extraction.ocr_uncertain else 0,
                validation_report_json=json.dumps(val_report_dict, separators=(",", ":")),
                error_summary=_sanitize_error_msg("; ".join(val.blocking_issues)) if val.blocking_issues else None,
                retrieved_at=dl.retrieved_at or ref_now,
            )
            session.add(rec)
            await session.flush()

            return {
                "document_id": doc_id,
                "ingestion_id": ing_id,
                "document_format": "pdf",
                "checksum_sha256": dl.checksum_sha256,
                "ingestion_status": rec.ingestion_status,
                "verification_status": doc.verification_status,
                "extracted_entries": created_entries,
                "extracted_passages": created_passages,
                "page_count": len(extraction.pages),
                "stream_state": stream_state,
                "extract_checkpoint": extract_checkpoint,
                "validation": val_report_dict,
            }
        finally:
            if cleanup_on_complete and stream_state.part_file_path and os.path.exists(stream_state.part_file_path):
                try:
                    os.remove(stream_state.part_file_path)
                except OSError:
                    pass

    @staticmethod
    async def get_coverage_summary(
        session: AsyncSession,
        *,
        board_code: Optional[str] = None,
        academic_year: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Student-safe summary of verified vs pending official coverage by board/class/subject.
        Never fabricates complete coverage when official PDFs remain pending.
        """
        await sync_official_curriculum_registry(session)
        stmt = select(CurriculumDocument)
        if board_code:
            stmt = stmt.where(CurriculumDocument.board_code == board_code)
        if academic_year:
            stmt = stmt.where(CurriculumDocument.academic_year == academic_year)
        docs = (await session.execute(stmt)).scalars().all()

        entry_rows = (
            await session.execute(
                select(
                    CurriculumEntry.board_code,
                    CurriculumEntry.verification_status,
                )
            )
        ).all()

        by_board: Dict[str, Dict[str, Any]] = {}
        for d in docs:
            bucket = by_board.setdefault(
                d.board_code,
                {
                    "board_code": d.board_code,
                    "board_name": d.board_name,
                    "verified_documents": 0,
                    "pending_documents": 0,
                    "superseded_documents": 0,
                    "verified_entries": 0,
                    "pending_entries": 0,
                    "coverage_complete": False,
                },
            )
            if d.lifecycle_status == "superseded":
                bucket["superseded_documents"] += 1
            elif d.verification_status == "verified_official":
                bucket["verified_documents"] += 1
            else:
                bucket["pending_documents"] += 1

        for b_c, ver in entry_rows:
            if b_c in by_board:
                if ver == "verified_official":
                    by_board[b_c]["verified_entries"] += 1
                else:
                    by_board[b_c]["pending_entries"] += 1

        for bucket in by_board.values():
            bucket["coverage_complete"] = (
                bucket["verified_documents"] > 0
                and bucket["pending_documents"] == 0
                and bucket["pending_entries"] == 0
            )

        return {
            "boards": list(by_board.values()),
            "total_documents": len(docs),
        }
