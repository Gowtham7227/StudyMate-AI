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

import hashlib
import json
import re
import uuid
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol, Tuple
from urllib.parse import urlparse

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


class CallableOCRAdapter:
    """Adapter wrapping a deterministic or external OCR callable cleanly."""

    def __init__(self, fn: Callable[[int, bytes, str], Tuple[str, float]]):
        self._fn = fn

    async def extract_page_text(self, page_number: int, page_bytes: bytes, *, language_hint: str = "en-IN") -> OCRPageResult:
        text, conf = self._fn(page_number, page_bytes, language_hint)
        c = max(0.0, min(1.0, float(conf)))
        return OCRPageResult(page_number=page_number, text=text or "", confidence=c, uncertain=c < 0.75 or not bool((text or "").strip()))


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


@dataclass
class TextExtractionResult:
    ok: bool
    pages: List[ExtractedPage] = field(default_factory=list)
    missing_pages: List[int] = field(default_factory=list)
    ocr_used: bool = False
    ocr_uncertain: bool = False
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


def _extract_pdf_operators_text(stream_text: str, cmap: Optional[Dict[str, str]] = None) -> str:
    if any(tok in stream_text for tok in ("<?xpacket", "x:xmpmeta", "IdentityAdobe", "/CIDInit")):
        return ""
    lines: List[str] = []
    # Match TJ arrays or (...) Tj operators line-by-line preserving order & kerning spacing
    for raw_line in stream_text.splitlines():
        if not any(op in raw_line for op in ("Tj", "TJ", "BT", "('", '("', ")")) and "<" not in raw_line:
            continue
        parts: List[str] = []
        # Extract literals, UTF-16/CMap hex tokens, and negative word-space kerning adjustments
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
        joined = " ".join("".join(parts).split()).strip()
        if joined and _is_clean_extracted_text_line(joined):
            lines.append(joined)
    if not lines and "BT" not in stream_text:
        return ""
    return "\n".join(lines)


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

        decompressed_streams: List[Tuple[bytes, bytes]] = []
        cmap: Dict[str, str] = {}
        for st in raw_streams:
            try:
                dec = zlib.decompress(st)
            except zlib.error:
                dec = st
            if dec and (b"beginbfchar" in dec or b"beginbfrange" in dec):
                _parse_tounicode_cmap(dec, cmap)
            decompressed_streams.append((st, dec))

        extracted_stream_texts: List[str] = []
        image_stream_count = 0
        for st, decompressed in decompressed_streams:
            text_candidate = ""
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
                    stream_str = decompressed.decode("utf-8", errors="ignore")
                    text_candidate = _extract_pdf_operators_text(stream_str, cmap=cmap or None)
                elif len(st) > 16 and (b"/Image" in content_bytes or document_format == "scanned_pdf"):
                    image_stream_count += 1
                    continue

            if text_candidate.strip():
                extracted_stream_texts.append(text_candidate.strip())

        pages: List[ExtractedPage] = []
        ocr_used_flag = False
        ocr_uncertain_flag = False

        if extracted_stream_texts:
            # Handle explicit [PAGE n] markers inside combined streams or 1 stream == 1 page
            combined_stream = "\n".join(extracted_stream_texts)
            if re.search(r"\[PAGE\s+\d+\]", combined_stream, re.IGNORECASE):
                return cls._split_marked_pages(combined_stream)
            for idx, txt in enumerate(extracted_stream_texts, start=1):
                pages.append(ExtractedPage(page_number=idx, text=txt))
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
                    error="Scanned PDF detected but no OCR text could be reliably extracted.",
                )
        else:
            return TextExtractionResult(ok=False, error="PDF contains no extractable text streams.")

        missing = [p.page_number for p in pages if not p.text.strip()]
        return TextExtractionResult(
            ok=True,
            pages=pages,
            missing_pages=missing,
            ocr_used=ocr_used_flag,
            ocr_uncertain=ocr_uncertain_flag,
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
_CHAPTER_RE = re.compile(r"^(?:Chapter|Ch\.?|అధ్యాయం)\s*(\d+)\s*[:.\-\s]+\s*(.+)$", re.IGNORECASE)
_NUM_CHAPTER_RE = re.compile(r"^(\d{1,2})\.\s+([A-Za-z\u0C00-\u0C7F].+)$")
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
    r"speed\s*=|lengths\s+of\s+the|left\s+front|list\s+of\s+the|similarly,|ease\s+of\s+use)",
    re.IGNORECASE,
)


def _is_plausible_numbered_chapter(ch_num: int, title: str) -> bool:
    t = title.strip()
    if not (1 <= ch_num <= 20):
        return False
    if len(t) < 5 or len(t) > 90 or len(t.split()) > 10:
        return False
    if t.endswith(("?", ",", ";", ":", "=", "!")):
        return False
    if "=" in t or _FALSE_CHAPTER_HINT_RE.search(t):
        return False
    if re.search(r"\b[A-D]\.\s+", t):
        return False
    good = sum(1 for c in t if ("A" <= c <= "Z") or ("a" <= c <= "z") or ("0" <= c <= "9") or c == " " or ("\u0C00" <= c <= "\u0C7F") or c in "-()'&,")
    if (good / max(1, len(t))) < 0.95:
        return False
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
        seen_numbers: set[int] = set()
        seen_titles: set[str] = set()

        for page in pages:
            p_num = page.page_number
            in_outcomes = False
            for raw_line in (page.text or "").splitlines():
                line = " ".join(raw_line.split()).strip()
                if not line:
                    continue

                # Check header provenance hints
                low = line.lower()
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

                # Check pipe-delimited multi-column table row:
                # supports "| 1 | Chapter Title | Outcome |" and "Chapter 1 | English Title | Telugu Title | ..."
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
                            if ch_num in seen_numbers or en_t.lower() in seen_titles:
                                if ch_num not in res.duplicate_chapters:
                                    res.duplicate_chapters.append(ch_num)
                            seen_numbers.add(ch_num)
                            seen_titles.add(en_t.lower())
                            ch_obj = ParsedChapter(
                                unit_name=current_unit,
                                chapter_number=ch_num,
                                chapter_title=en_t,
                                chapter_title_telugu=te_t,
                                topic_title=en_t,
                                learning_outcomes=outcomes,
                                outcome_source="official_extracted" if outcomes else "unavailable",
                                source_page=p_num,
                                raw_column_or_table=True,
                            )
                            res.chapters.append(ch_obj)
                            last_chapter = ch_obj
                            in_outcomes = False
                            continue

                # Check explicit Chapter line (`Chapter N: Title` or tightly-validated `N. Chapter Title`)
                m_ch = _CHAPTER_RE.match(line)
                if not m_ch:
                    m_num = _NUM_CHAPTER_RE.match(line)
                    if m_num and _is_plausible_numbered_chapter(int(m_num.group(1)), m_num.group(2)):
                        m_ch = m_num
                if m_ch:
                    ch_num = int(m_ch.group(1))
                    en_t, te_t = _split_bilingual_title(m_ch.group(2).strip())
                    if ch_num in seen_numbers or en_t.lower() in seen_titles:
                        if ch_num not in res.duplicate_chapters:
                            res.duplicate_chapters.append(ch_num)
                    seen_numbers.add(ch_num)
                    seen_titles.add(en_t.lower())
                    ch_obj = ParsedChapter(
                        unit_name=current_unit,
                        chapter_number=ch_num,
                        chapter_title=en_t,
                        chapter_title_telugu=te_t,
                        topic_title=en_t,
                        learning_outcomes=[],
                        outcome_source="unavailable",
                        source_page=p_num,
                    )
                    res.chapters.append(ch_obj)
                    last_chapter = ch_obj
                    in_outcomes = False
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
            max_n = max(seen_numbers)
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
