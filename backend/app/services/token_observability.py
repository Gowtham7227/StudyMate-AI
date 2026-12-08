"""
Privacy-Safe LLM Token Usage & Cost Observability.

Captures provider-reported token usage, model attribution, latency, streaming status,
and configurable per-1M-token cost estimates across the 7-agent LangGraph pipeline
without storing prompts, transcripts, responses, PII, or pricing config in user state.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from backend.app.services.observability import OperationalTelemetrySink, sanitize_code

logger = logging.getLogger("uvicorn.error")

USAGE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ModelPricing:
    """Configured USD pricing per 1,000,000 tokens for a specific model."""

    input_per_1m_usd: float
    output_per_1m_usd: float

    def __post_init__(self) -> None:
        for field_name, val in (
            ("input_per_1m_usd", self.input_per_1m_usd),
            ("output_per_1m_usd", self.output_per_1m_usd),
        ):
            if (
                not isinstance(val, (int, float))
                or isinstance(val, bool)
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise ValueError(f"{field_name} must be a finite non-negative number.")


def _parse_pricing_entry(raw_entry: Any) -> Optional[ModelPricing]:
    """Parse a single model pricing dictionary cleanly; return None if invalid."""
    if not isinstance(raw_entry, dict):
        return None
    raw_in = raw_entry.get(
        "input_per_1m_usd",
        raw_entry.get("input_usd_per_1m", raw_entry.get("input")),
    )
    raw_out = raw_entry.get(
        "output_per_1m_usd",
        raw_entry.get("output_usd_per_1m", raw_entry.get("output")),
    )
    if raw_in is None or raw_out is None:
        return None
    try:
        return ModelPricing(
            input_per_1m_usd=float(raw_in),
            output_per_1m_usd=float(raw_out),
        )
    except (TypeError, ValueError):
        return None


def load_model_pricing_from_env(raw_json: Optional[str] = None) -> Dict[str, ModelPricing]:
    """
    Load operator-configured model pricing from `LLM_MODEL_PRICING_JSON`.

    Intentionally returns `{}` when unconfigured (no hardcoded assumed Gemini prices)
    so unpriced models report unknown cost (`None`) rather than fabricated values.
    Never raises on malformed config so student turns cannot be disrupted.
    """
    candidate = raw_json if raw_json is not None else os.getenv("LLM_MODEL_PRICING_JSON", "")
    cleaned = (candidate or "").strip()
    if not cleaned:
        return {}

    try:
        parsed = json.loads(cleaned)
    except Exception as exc:
        logger.warning("Ignoring invalid LLM_MODEL_PRICING_JSON configuration: %s", type(exc).__name__)
        return {}

    if not isinstance(parsed, dict):
        logger.warning("Ignoring non-object LLM_MODEL_PRICING_JSON configuration.")
        return {}

    pricing: Dict[str, ModelPricing] = {}
    for model_name, raw_entry in parsed.items():
        if not isinstance(model_name, str) or not model_name.strip():
            continue
        entry = _parse_pricing_entry(raw_entry)
        if entry is not None:
            pricing[model_name.strip()] = entry
    return pricing


def _lookup_model_pricing(
    model_name: Optional[str],
    pricing_map: Optional[Dict[str, ModelPricing]],
) -> Optional[ModelPricing]:
    if not model_name or not pricing_map:
        return None
    normalized = model_name.strip()
    if normalized in pricing_map:
        return pricing_map[normalized]
    lowered = normalized.lower()
    for key, val in pricing_map.items():
        if key.strip().lower() == lowered:
            return val
    return None


def estimate_call_cost_usd(
    *,
    model: Optional[str],
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> Tuple[Optional[float], str]:
    """
    Estimate USD cost for a single LLM call using configured per-1M-token rates.
    Returns `(cost_usd, "estimated")` only when model pricing and both input/output
    token counts are known; otherwise returns `(None, "unknown")` (never `0.0`).
    """
    active_pricing = pricing_map if pricing_map is not None else load_model_pricing_from_env()
    rate = _lookup_model_pricing(model, active_pricing)
    if rate is None or input_tokens is None or output_tokens is None:
        return None, "unknown"

    cost = (
        (float(input_tokens) / 1_000_000.0) * float(rate.input_per_1m_usd)
        + (float(output_tokens) / 1_000_000.0) * float(rate.output_per_1m_usd)
    )
    return round(cost, 8), "estimated"


def _coerce_nonneg_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val if val >= 0 else None


def _coerce_nonneg_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    num = float(val)
    if not math.isfinite(num) or num < 0.0:
        return None
    return round(num, 2)


def _extract_token_breakdown(usage_obj: Any) -> Tuple[Optional[int], Optional[int], Optional[int], str]:
    """
    Normalize a TokenUsage-like object into `(input_tokens, output_tokens, total_tokens, availability)`
    without inventing counts when provider metadata is missing or partial.
    """
    if usage_obj is None:
        return None, None, None, "unavailable"

    if getattr(usage_obj, "usage_available", True) is False:
        return None, None, None, "unavailable"

    raw_prompt = _coerce_nonneg_int(getattr(usage_obj, "prompt_tokens", None))
    raw_cand = _coerce_nonneg_int(getattr(usage_obj, "candidate_tokens", None))
    raw_total = _coerce_nonneg_int(getattr(usage_obj, "total_tokens", None))

    prompt_avail = getattr(usage_obj, "prompt_tokens_available", None)
    cand_avail = getattr(usage_obj, "candidate_tokens_available", None)
    total_avail = getattr(usage_obj, "total_tokens_available", None)

    if prompt_avail is False:
        raw_prompt = None
    if cand_avail is False:
        raw_cand = None
    if total_avail is False:
        raw_total = None

    # Handle shorthand mocks like TokenUsage(total_tokens=40) where input/output split was omitted.
    if (
        prompt_avail is None
        and cand_avail is None
        and raw_prompt == 0
        and raw_cand == 0
        and raw_total is not None
        and raw_total > 0
    ):
        return None, None, raw_total, "partial"

    if raw_prompt is None and raw_cand is None and raw_total is None:
        return None, None, None, "unavailable"

    if raw_prompt is not None and raw_cand is not None:
        if raw_total is None:
            raw_total = raw_prompt + raw_cand
        return raw_prompt, raw_cand, raw_total, "complete"

    return raw_prompt, raw_cand, raw_total, "partial"


def build_llm_usage_event(
    *,
    agent_name: str,
    model: Any = None,
    usage: Any = None,
    latency_ms: Any = None,
    correlation_id: Optional[str] = None,
    streamed: bool = False,
    interrupted: bool = False,
    call_id: Optional[str] = None,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> Dict[str, Any]:
    """Build a serializable, privacy-safe per-invocation usage record."""
    clean_agent = sanitize_code(agent_name, "unknown_agent", max_len=64) or "unknown_agent"
    clean_model = model.strip()[:120] if isinstance(model, str) and model.strip() else "unknown"
    in_tok, out_tok, tot_tok, availability = _extract_token_breakdown(usage)
    if interrupted and availability == "complete":
        # Interrupted streams do not guarantee complete terminal billing metadata.
        availability = "partial"

    cost_usd, cost_status = estimate_call_cost_usd(
        model=None if clean_model == "unknown" else clean_model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        pricing_map=pricing_map,
    )
    clean_latency = _coerce_nonneg_float(latency_ms)

    return {
        "call_id": call_id or uuid.uuid4().hex[:12],
        "agent": clean_agent,
        "model": clean_model,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
        "availability": availability,
        "estimated_cost_usd": cost_usd,
        "cost_status": cost_status,
        "latency_ms": clean_latency,
        "streamed": bool(streamed),
        "interrupted": bool(interrupted),
        "correlation_id": sanitize_code(correlation_id, None, max_len=64) if correlation_id else None,
        "recorded_at_ms": round(time.time() * 1000.0, 2),
    }


def merge_usage_events(
    primary_events: Optional[Iterable[Dict[str, Any]]],
    extra_events: Optional[Iterable[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Merge usage events cleanly while deduplicating by `call_id` (no double counting)."""
    merged: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for source in (primary_events or (), extra_events or ()):
        for item in source:
            if not isinstance(item, dict):
                continue
            cid = item.get("call_id")
            if isinstance(cid, str) and cid:
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
            merged.append(dict(item))
    return merged


def _combine_availability(states: List[str]) -> str:
    if not states:
        return "none"
    unique = set(states)
    if unique == {"complete"}:
        return "complete"
    if unique == {"unavailable"}:
        return "unavailable"
    return "partial"


def _aggregate_group(
    items: List[Dict[str, Any]],
    *,
    include_stream_flags: bool,
) -> Dict[str, Any]:
    known_in = [i["input_tokens"] for i in items if i.get("input_tokens") is not None]
    known_out = [i["output_tokens"] for i in items if i.get("output_tokens") is not None]
    known_tot = [i["total_tokens"] for i in items if i.get("total_tokens") is not None]
    known_costs = [i["estimated_cost_usd"] for i in items if i.get("estimated_cost_usd") is not None]
    latencies = [i["latency_ms"] for i in items if i.get("latency_ms") is not None]
    availability = _combine_availability([str(i.get("availability", "unavailable")) for i in items])

    if not items:
        cost_usd: Optional[float] = 0.0
        cost_status = "not_applicable"
    elif len(known_costs) == len(items):
        cost_usd = round(sum(known_costs), 8)
        cost_status = "estimated"
    elif known_costs:
        cost_usd = round(sum(known_costs), 8)
        cost_status = "partial"
    else:
        cost_usd = None
        cost_status = "unknown"

    bucket: Dict[str, Any] = {
        "calls": len(items),
        "input_tokens": sum(known_in) if known_in else None,
        "output_tokens": sum(known_out) if known_out else None,
        "total_tokens": sum(known_tot) if known_tot else None,
        "availability": availability,
        "estimated_cost_usd": cost_usd,
        "cost_status": cost_status,
        "latency_ms": round(sum(latencies), 2) if latencies else None,
    }
    if include_stream_flags:
        bucket["streamed_calls"] = sum(1 for i in items if i.get("streamed"))
        bucket["interrupted_calls"] = sum(1 for i in items if i.get("interrupted"))
    return bucket


def summarize_llm_usage(
    state_or_events: Any,
    *,
    correlation_id: Optional[str] = None,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> Dict[str, Any]:
    """
    Aggregate per-turn LLM usage across all agents and models into a compact,
    versioned, privacy-safe summary suitable for `ConversationTurn.token_usage_json`.
    """
    if isinstance(state_or_events, dict):
        raw_events = state_or_events.get("llm_usage_events") or []
        resolved_corr = correlation_id or state_or_events.get("correlation_id")
    else:
        raw_events = state_or_events or []
        resolved_corr = correlation_id

    events = merge_usage_events(raw_events)
    if pricing_map is not None:
        repriced: List[Dict[str, Any]] = []
        for ev in events:
            copy_ev = dict(ev)
            cost_usd, cost_status = estimate_call_cost_usd(
                model=None if copy_ev.get("model") == "unknown" else copy_ev.get("model"),
                input_tokens=copy_ev.get("input_tokens"),
                output_tokens=copy_ev.get("output_tokens"),
                pricing_map=pricing_map,
            )
            copy_ev["estimated_cost_usd"] = cost_usd
            copy_ev["cost_status"] = cost_status
            repriced.append(copy_ev)
        events = repriced

    by_agent_items: Dict[str, List[Dict[str, Any]]] = {}
    by_model_items: Dict[str, List[Dict[str, Any]]] = {}
    for ev in events:
        by_agent_items.setdefault(str(ev.get("agent", "unknown_agent")), []).append(ev)
        by_model_items.setdefault(str(ev.get("model", "unknown")), []).append(ev)

    if not events:
        totals: Dict[str, Any] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "cost_status": "not_applicable",
            "cost_label": "estimate",
            "availability": "none",
            "latency_ms": None,
        }
    else:
        agg = _aggregate_group(events, include_stream_flags=False)
        totals = {
            "input_tokens": agg["input_tokens"],
            "output_tokens": agg["output_tokens"],
            "total_tokens": agg["total_tokens"],
            "estimated_cost_usd": agg["estimated_cost_usd"],
            "cost_status": agg["cost_status"],
            "cost_label": "estimate",
            "availability": agg["availability"],
            "latency_ms": agg["latency_ms"],
        }

    return {
        "version": USAGE_SCHEMA_VERSION,
        "correlation_id": sanitize_code(resolved_corr, None, max_len=64) if resolved_corr else None,
        "llm_calls": len(events),
        "totals": totals,
        "by_agent": {
            agent: _aggregate_group(items, include_stream_flags=True)
            for agent, items in sorted(by_agent_items.items())
        },
        "by_model": {
            model: _aggregate_group(items, include_stream_flags=False)
            for model, items in sorted(by_model_items.items())
        },
    }


def record_agent_llm_usage(
    state: Dict[str, Any],
    *,
    agent_name: str,
    model: Any = None,
    usage: Any = None,
    latency_ms: Any = None,
    streamed: bool = False,
    interrupted: bool = False,
    call_id: Optional[str] = None,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> Dict[str, Any]:
    """
    Append an invocation usage event using copy-on-write on `state["llm_usage_events"]`
    and refresh `state["token_usage_summary"]` safely without shared list mutation.
    """
    try:
        corr_id = state.get("correlation_id")
        entry = build_llm_usage_event(
            agent_name=agent_name,
            model=model,
            usage=usage,
            latency_ms=latency_ms,
            correlation_id=corr_id,
            streamed=streamed,
            interrupted=interrupted,
            call_id=call_id,
            pricing_map=pricing_map,
        )
        existing = list(state.get("llm_usage_events") or [])
        existing.append(entry)
        state["llm_usage_events"] = existing
        state["token_usage_summary"] = summarize_llm_usage(
            existing,
            correlation_id=corr_id,
            pricing_map=pricing_map,
        )
        return entry
    except Exception as exc:
        logger.warning("Non-fatal usage tracking error in %s: %s", agent_name, type(exc).__name__)
        return {}


def record_usage_telemetry(
    telemetry_sink: Optional[OperationalTelemetrySink],
    summary: Dict[str, Any],
    *,
    component: str,
    correlation_id: Optional[str] = None,
    trace_id: Optional[str] = None,
) -> None:
    """
    Record bounded, privacy-safe numeric usage metrics into `OperationalTelemetrySink`.
    Respects `sanitize_attributes` (never passes sensitive keys or raw prompts/PII).
    Never raises if telemetry sink is unavailable or fails.
    """
    if telemetry_sink is None or not isinstance(summary, dict):
        return

    try:
        llm_calls = int(summary.get("llm_calls", 0) or 0)
        totals = summary.get("totals") or {}
        by_agent = summary.get("by_agent") or {}
        by_model = summary.get("by_model") or {}

        telemetry_sink.record_metric(
            "llm_calls_per_turn",
            float(llm_calls),
            component="llm",
            unit="count",
        )

        in_tok = totals.get("input_tokens")
        out_tok = totals.get("output_tokens")
        tot_tok = totals.get("total_tokens")
        est_cost = totals.get("estimated_cost_usd")

        if in_tok is not None:
            telemetry_sink.record_metric("llm_input_tokens", float(in_tok), component="llm", unit="tokens")
        if out_tok is not None:
            telemetry_sink.record_metric("llm_output_tokens", float(out_tok), component="llm", unit="tokens")
        if tot_tok is not None:
            telemetry_sink.record_metric("llm_total_tokens", float(tot_tok), component="llm", unit="tokens")
        if est_cost is not None and totals.get("cost_status") in ("estimated", "partial"):
            telemetry_sink.record_metric(
                "llm_estimated_cost_micro_usd",
                float(est_cost) * 1_000_000.0,
                component="llm",
                unit="micro_usd",
            )

        for agent_name, stats in by_agent.items():
            safe_agent = sanitize_code(agent_name, "agent", max_len=32) or "agent"
            telemetry_sink.record_metric(
                f"agent.{safe_agent}.calls",
                float(stats.get("calls", 0) or 0),
                component="llm",
                unit="count",
            )
            if stats.get("total_tokens") is not None:
                telemetry_sink.record_metric(
                    f"agent.{safe_agent}.tokens",
                    float(stats["total_tokens"]),
                    component="llm",
                    unit="tokens",
                )

        for model_name, stats in by_model.items():
            safe_model = sanitize_code(model_name, "model", max_len=40) or "model"
            telemetry_sink.record_metric(
                f"model.{safe_model}.calls",
                float(stats.get("calls", 0) or 0),
                component="llm",
                unit="count",
            )
            if stats.get("total_tokens") is not None:
                telemetry_sink.record_metric(
                    f"model.{safe_model}.tokens",
                    float(stats["total_tokens"]),
                    component="llm",
                    unit="tokens",
                )

        # Event attributes avoid keys containing "token" because `sanitize_attributes`
        # scrubs any attribute key containing "token" for credential defense-in-depth.
        event_attrs: Dict[str, Any] = {
            "channel": sanitize_code(component, "api", max_len=32) or "api",
            "llm_calls": llm_calls,
            "availability": totals.get("availability", "none"),
            "cost_status": totals.get("cost_status", "unknown"),
            "agents_used": sorted(by_agent.keys()),
            "models_used": sorted(by_model.keys()),
            "input_count": in_tok,
            "output_count": out_tok,
            "total_count": tot_tok,
        }
        if est_cost is not None:
            event_attrs["estimated_cost_usd"] = est_cost

        telemetry_sink.record_event(
            "llm_turn_usage",
            component="llm",
            outcome=str(totals.get("availability", "none")),
            correlation_id=correlation_id or summary.get("correlation_id"),
            trace_id=trace_id,
            duration_ms=totals.get("latency_ms"),
            attributes=event_attrs,
        )
    except Exception as exc:
        logger.warning("Non-fatal telemetry recording error: %s", type(exc).__name__)
