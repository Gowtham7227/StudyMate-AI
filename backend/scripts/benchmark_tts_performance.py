#!/usr/bin/env python3
"""
ARCH-01 Phase 6C — Standalone TTS Performance Benchmark Harness.

Measures and compares sequential versus bounded parallel TTS synthesis
under varying section counts (1, 3, 5) and concurrent request loads (1, 3).
Operates in isolated mock mode by default, strictly decoupled from live network calls.

Features:
- Standalone execution with zero live network calls in default mock mode.
- Explicit opt-in safety guard for live provider mode (blocked in Stage 2).
- Synthetic academic Telugu and English test corpus (zero student PII).
- Accurate time.perf_counter() elapsed-time tracking across 10 distinct metrics.
- Statistical percentiles (count, min, max, mean, median, p50, p95, p99).
- Small-sample warnings when sample count < 20.
- Isolated temporary benchmark directory with complete post-run cleanup.
- JSON export and formatted console summary tables.
"""

import os
import sys
import time
import math
import uuid
import random
import shutil
import tempfile
import argparse
import asyncio
import threading
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Any

# Ensure backend root is on sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

from backend.app.services.tts_service import (
    GnaniTimbreAdapter,
    ensure_tts_slot_pool,
    cleanup_abandoned_temp_files,
    TTSException,
    TTSTimeoutException,
)
from backend.app.config import load_environment, validate_config

# Standard 16kHz Mono 16-bit PCM WAV Header + 100ms silence
SAMPLE_RATE = 16000
NUM_CHANNELS = 1
BITS_PER_SAMPLE = 16
NUM_SAMPLES = 1600  # 100ms
BYTE_RATE = SAMPLE_RATE * NUM_CHANNELS * (BITS_PER_SAMPLE // 8)
BLOCK_ALIGN = NUM_CHANNELS * (BITS_PER_SAMPLE // 8)
DATA_SIZE = NUM_SAMPLES * BLOCK_ALIGN
RIFF_SIZE = 36 + DATA_SIZE

MOCK_WAV_HEADER = (
    b"RIFF" + RIFF_SIZE.to_bytes(4, "little") +
    b"WAVEfmt " + (16).to_bytes(4, "little") +
    (1).to_bytes(2, "little") + (NUM_CHANNELS).to_bytes(2, "little") +
    SAMPLE_RATE.to_bytes(4, "little") + BYTE_RATE.to_bytes(4, "little") +
    BLOCK_ALIGN.to_bytes(2, "little") + BITS_PER_SAMPLE.to_bytes(2, "little") +
    b"data" + DATA_SIZE.to_bytes(4, "little") +
    (b"\x00" * DATA_SIZE)
)

# Standardized Synthetic Academic Curriculum Sections (zero PII)
SYNTHETIC_ACADEMIC_SECTIONS = [
    {
        "index": 0,
        "title": "పరిచయం (Introduction)",
        "text": "న్యూటన్ రెండవ నియమం ప్రకారం బలం ద్రవ్యరాశి మరియు త్వరణం లబ్ధానికి సమానం.",
        "language": "te-IN",
    },
    {
        "index": 1,
        "title": "సూత్రం (Formula)",
        "text": "ఫలిత బలం సూత్రం ఎఫ్ సమానం ఎం గుణించబడిన ఎ. F equals m times a.",
        "language": "te-IN",
    },
    {
        "index": 2,
        "title": "ఉత్పాదన (Derivation)",
        "text": "ద్రవ్యవేగంలో మార్పు రేటు ప్రయోగించిన బాహ్య బలానికి అనులోమానుపాతంలో ఉంటుంది.",
        "language": "te-IN",
    },
    {
        "index": 3,
        "title": "Units and Measurement",
        "text": "In the International System of Units, mass is in kilograms and force is in Newtons.",
        "language": "en-IN",
    },
    {
        "index": 4,
        "title": "అనువర్తనం (Application)",
        "text": "రాకెట్ ప్రయోగం మరియు వాహనాల వేగం నియంత్రణలో ఈ ప్రాథమిక నియమం కీలక పాత్ర పోషిస్తుంది.",
        "language": "te-IN",
    },
]


# ==============================================================================
# Metric Data Structures
# ==============================================================================

@dataclass
class SectionMetricSample:
    request_id: str
    section_index: int
    char_count: int
    slot_wait_sec: float = 0.0
    semaphore_wait_sec: float = 0.0
    provider_latency_sec: float = 0.0
    synthesis_duration_sec: float = 0.0
    cleanup_success: bool = True
    success: bool = True
    error_message: Optional[str] = None


@dataclass
class RequestMetricSample:
    request_id: str
    sections_count: int
    time_to_first_audio_sec: float = 0.0
    total_request_duration_sec: float = 0.0
    completed_sections: int = 0
    failed_sections: int = 0
    section_samples: List[SectionMetricSample] = field(default_factory=list)


@dataclass
class ScenarioSummary:
    scenario_name: str
    mode: str  # "parallel" or "sequential"
    sections_per_request: int
    concurrent_requests: int
    iterations: int
    total_benchmark_time_sec: float
    max_active_workers: int
    temp_cleanup_leaks: int
    request_samples: List[RequestMetricSample] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


# ==============================================================================
# Thread-safe Worker Metrics Collector
# ==============================================================================

class BenchmarkWorkerCollector:
    """Thread-safe per-section collector passed to GnaniTimbreAdapter."""
    def __init__(self, section_sample: SectionMetricSample):
        self.sample = section_sample
        self._lock = threading.Lock()

    def record_worker_timing(self, slot_wait_sec: float, provider_latency_sec: float, success: bool = True) -> None:
        with self._lock:
            self.sample.slot_wait_sec = slot_wait_sec
            self.sample.provider_latency_sec = provider_latency_sec
            if not success:
                self.sample.success = False

    def record_cleanup(self, cleanup_ok: bool) -> None:
        with self._lock:
            self.sample.cleanup_success = bool(cleanup_ok)


# ==============================================================================
# Mock Provider Client
# ==============================================================================

class MockGnaniTTSClient:
    """
    Deterministic in-memory mock for GnaniTTSClient.
    Zero network requests. Configurable base latency, jitter, and failure injection.
    """
    def __init__(
        self,
        base_latency_sec: float = 0.08,
        jitter_sec: float = 0.02,
        failure_rate: float = 0.0,
        fail_indices: Optional[set] = None,
    ):
        self.base_latency_sec = base_latency_sec
        self.jitter_sec = jitter_sec
        self.failure_rate = failure_rate
        self.fail_indices = fail_indices or set()
        self.call_count = 0
        self._lock = threading.Lock()

    def synthesize(self, text: str, voice: str, model: str, language: str, output_file: str) -> None:
        with self._lock:
            self.call_count += 1
            call_idx = self.call_count

        # Compute simulated latency
        jitter = random.uniform(-self.jitter_sec, self.jitter_sec) if self.jitter_sec > 0 else 0.0
        sleep_dur = max(0.001, self.base_latency_sec + jitter)
        time.sleep(sleep_dur)

        # Failure injection
        if call_idx in self.fail_indices or (self.failure_rate > 0 and random.random() < self.failure_rate):
            raise TTSException(f"Simulated mock provider failure on call #{call_idx}")

        # Write valid mock WAV audio
        with open(output_file, "wb") as f:
            f.write(MOCK_WAV_HEADER)


class LiveGnaniClientWrapper:
    """
    Wraps GnaniTTSClient for live benchmarking in Phase 6C Stage 3.
    Intercepts and inspects HTTP response headers for rate limit or credit consumption metadata.
    Enforces a strict hard budget cap on cumulative live requests.
    """
    def __init__(self, real_client: Any, max_budget_credits: int = 500):
        self._real_client = real_client
        self.max_budget_credits = max_budget_credits
        self.call_count = 0
        self.total_chars_synthesized = 0
        self.last_status_code: Optional[int] = None
        self.last_audio_bytes_len = 0
        self.last_response_headers: Dict[str, str] = {}
        self.credit_metadata_detected: Dict[str, str] = {}
        self._lock = threading.Lock()

    def synthesize(self, text: str, voice: str, model: str, language: str, output_file: str) -> bytes:
        with self._lock:
            # Enforce hard budget limit
            if self.call_count >= self.max_budget_credits:
                raise RuntimeError(
                    f"BUDGET CAP EXCEEDED: Reached maximum authorized limit of {self.max_budget_credits} live calls."
                )
            self.call_count += 1
            self.total_chars_synthesized += len(text)

        import requests
        orig_post = requests.post
        captured_headers: Dict[str, str] = {}
        captured_status = None

        def hooked_post(*args, **kwargs):
            nonlocal captured_status
            resp = orig_post(*args, **kwargs)
            captured_status = resp.status_code
            captured_headers.clear()
            # Capture headers, strictly scrubbing sensitive keys
            for hk, hv in resp.headers.items():
                if hk.lower() not in ("authorization", "x-api-key-id", "cookie", "set-cookie"):
                    captured_headers[hk] = hv
            return resp

        try:
            requests.post = hooked_post
            res = self._real_client.synthesize(
                text=text,
                voice=voice,
                model=model,
                language=language,
                output_file=output_file,
            )
            if isinstance(res, (bytes, bytearray)):
                self.last_audio_bytes_len = len(res)
            elif output_file and os.path.exists(output_file):
                self.last_audio_bytes_len = os.path.getsize(output_file)
            return res
        finally:
            requests.post = orig_post
            with self._lock:
                self.last_status_code = captured_status
                self.last_response_headers = captured_headers
                # Inspect for credit/quota headers
                for k, v in captured_headers.items():
                    k_lower = k.lower()
                    if any(term in k_lower for term in ("credit", "quota", "usage", "balance", "ratelimit", "remaining")):
                        self.credit_metadata_detected[k] = v


# ==============================================================================
# Statistical Calculations
# ==============================================================================

def calculate_percentile(sorted_values: List[float], p: float) -> float:
    """Computes percentile with linear interpolation."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    idx = (len(sorted_values) - 1) * p
    lower = math.floor(idx)
    upper = math.ceil(idx)
    if lower == upper:
        return sorted_values[int(idx)]
    d0 = sorted_values[lower] * (upper - idx)
    d1 = sorted_values[upper] * (idx - lower)
    return d0 + d1


def compute_distribution_stats(values: List[float]) -> Dict[str, Any]:
    """Computes comprehensive distribution metrics including sample-size check."""
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "median": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "small_sample_warning": False,
        }

    sorted_vals = sorted(values)
    n = len(sorted_vals)
    val_min = sorted_vals[0]
    val_max = sorted_vals[-1]
    val_mean = sum(sorted_vals) / n
    val_median = calculate_percentile(sorted_vals, 0.50)
    val_p50 = val_median
    val_p95 = calculate_percentile(sorted_vals, 0.95)
    val_p99 = calculate_percentile(sorted_vals, 0.99)
    small_sample = n < 20

    return {
        "count": n,
        "min": round(val_min, 4),
        "max": round(val_max, 4),
        "mean": round(val_mean, 4),
        "median": round(val_median, 4),
        "p50": round(val_p50, 4),
        "p95": round(val_p95, 4),
        "p99": round(val_p99, 4),
        "small_sample_warning": small_sample,
    }


# ==============================================================================
# Benchmark Runner
# ==============================================================================

class TTSBenchmarkRunner:
    """Orchestrates benchmark scenarios in dedicated isolated directories."""

    def __init__(
        self,
        mock_client: Optional[object] = None,
        max_concurrency: int = 3,
        base_temp_dir: Optional[str] = None,
    ):
        self.mock_client = mock_client or MockGnaniTTSClient()
        self.max_concurrency = max_concurrency
        self.base_temp_dir = base_temp_dir or os.path.join(
            tempfile.gettempdir(), f"tts_bench_{uuid.uuid4().hex[:8]}"
        )
        os.makedirs(self.base_temp_dir, exist_ok=True)
        # Initialize isolated persistent 32-slot pool in benchmark directory
        ensure_tts_slot_pool(temp_dir=self.base_temp_dir)

        self.adapter = GnaniTimbreAdapter(
            client=self.mock_client,
            temp_dir=self.base_temp_dir,
            timeout=8,
        )

        # Concurrency tracking
        self.current_active_workers = 0
        self.peak_active_workers = 0
        self._worker_lock = threading.Lock()

    def _on_worker_enter(self) -> None:
        with self._worker_lock:
            self.current_active_workers += 1
            if self.current_active_workers > self.peak_active_workers:
                self.peak_active_workers = self.current_active_workers

    def _on_worker_exit(self) -> None:
        with self._worker_lock:
            self.current_active_workers = max(0, self.current_active_workers - 1)

    async def _synthesize_single_section(
        self,
        sec: dict,
        req_id: str,
        semaphore: Optional[asyncio.Semaphore],
        record_first_audio_cb: Any,
    ) -> SectionMetricSample:
        sample = SectionMetricSample(
            request_id=req_id,
            section_index=sec["index"],
            char_count=len(sec["text"]),
        )
        collector = BenchmarkWorkerCollector(sample)

        t_sem_start = time.perf_counter()
        if semaphore is not None:
            async with semaphore:
                sample.semaphore_wait_sec = time.perf_counter() - t_sem_start
                t_synth_start = time.perf_counter()
                self._on_worker_enter()
                try:
                    audio_bytes = await self.adapter.synthesize(
                        text=sec["text"],
                        language=sec["language"],
                        metrics_collector=collector,
                    )
                    sample.synthesis_duration_sec = time.perf_counter() - t_synth_start
                    sample.success = bool(audio_bytes and len(audio_bytes) > 0)
                    if sample.success and sec["index"] == 0:
                        record_first_audio_cb()
                except Exception as ex:
                    sample.synthesis_duration_sec = time.perf_counter() - t_synth_start
                    sample.success = False
                    sample.error_message = str(ex)
                finally:
                    self._on_worker_exit()
        else:
            # Sequential execution (no semaphore queueing)
            t_synth_start = time.perf_counter()
            self._on_worker_enter()
            try:
                audio_bytes = await self.adapter.synthesize(
                    text=sec["text"],
                    language=sec["language"],
                    metrics_collector=collector,
                )
                sample.synthesis_duration_sec = time.perf_counter() - t_synth_start
                sample.success = bool(audio_bytes and len(audio_bytes) > 0)
                if sample.success and sec["index"] == 0:
                    record_first_audio_cb()
            except Exception as ex:
                sample.synthesis_duration_sec = time.perf_counter() - t_synth_start
                sample.success = False
                sample.error_message = str(ex)
            finally:
                self._on_worker_exit()

        return sample

    async def _execute_single_request(
        self,
        sections: List[dict],
        mode: str,
    ) -> RequestMetricSample:
        req_id = f"req_{uuid.uuid4().hex[:8]}"
        req_sample = RequestMetricSample(
            request_id=req_id,
            sections_count=len(sections),
        )

        first_audio_recorded = False
        t_req_start = time.perf_counter()

        def _record_first_audio():
            nonlocal first_audio_recorded
            if not first_audio_recorded:
                first_audio_recorded = True
                req_sample.time_to_first_audio_sec = time.perf_counter() - t_req_start

        if mode == "parallel":
            # Per-request concurrency semaphore matching production tutor.py
            semaphore = asyncio.Semaphore(self.max_concurrency)
            tasks = [
                asyncio.create_task(
                    self._synthesize_single_section(sec, req_id, semaphore, _record_first_audio)
                )
                for sec in sections
            ]
            section_results = await asyncio.gather(*tasks, return_exceptions=False)
        else:
            # Sequential execution: sections synthesized one after another
            section_results = []
            for sec in sections:
                res = await self._synthesize_single_section(sec, req_id, None, _record_first_audio)
                section_results.append(res)

        req_sample.total_request_duration_sec = time.perf_counter() - t_req_start
        if not first_audio_recorded:
            req_sample.time_to_first_audio_sec = req_sample.total_request_duration_sec

        req_sample.section_samples = section_results
        req_sample.completed_sections = sum(1 for s in section_results if s.success)
        req_sample.failed_sections = sum(1 for s in section_results if not s.success)

        return req_sample

    async def run_scenario(
        self,
        scenario_name: str,
        section_count: int,
        concurrent_requests: int,
        iterations: int,
        mode: str,
    ) -> ScenarioSummary:
        """Executes a benchmark scenario across specified iterations."""
        sections = SYNTHETIC_ACADEMIC_SECTIONS[:section_count]
        all_req_samples: List[RequestMetricSample] = []
        self.peak_active_workers = 0

        t_bench_start = time.perf_counter()

        for _ in range(iterations):
            if concurrent_requests == 1:
                req_sample = await self._execute_single_request(sections, mode)
                all_req_samples.append(req_sample)
            else:
                req_tasks = [
                    asyncio.create_task(self._execute_single_request(sections, mode))
                    for _ in range(concurrent_requests)
                ]
                req_samples = await asyncio.gather(*req_tasks)
                all_req_samples.extend(req_samples)

        total_bench_time = time.perf_counter() - t_bench_start

        # Check for any temporary synthesis file leakage in isolated directory
        leaked_files = 0
        try:
            entries = os.listdir(self.base_temp_dir)
            for entry in entries:
                if entry.startswith("tts_tmp_") and entry.endswith(".wav"):
                    leaked_files += 1
        except Exception:
            pass

        # Flatten section metrics
        all_section_samples = [s for r in all_req_samples for s in r.section_samples]

        stats = {
            "provider_latency": compute_distribution_stats([s.provider_latency_sec for s in all_section_samples]),
            "slot_wait": compute_distribution_stats([s.slot_wait_sec for s in all_section_samples]),
            "semaphore_wait": compute_distribution_stats([s.semaphore_wait_sec for s in all_section_samples]),
            "section_duration": compute_distribution_stats([s.synthesis_duration_sec for s in all_section_samples]),
            "time_to_first_audio": compute_distribution_stats([r.time_to_first_audio_sec for r in all_req_samples]),
            "total_request_duration": compute_distribution_stats([r.total_request_duration_sec for r in all_req_samples]),
            "cleanup_success_rate": (
                sum(1 for s in all_section_samples if s.cleanup_success) / len(all_section_samples)
                if all_section_samples else 1.0
            ),
            "section_success_rate": (
                sum(1 for s in all_section_samples if s.success) / len(all_section_samples)
                if all_section_samples else 1.0
            ),
        }

        return ScenarioSummary(
            scenario_name=scenario_name,
            mode=mode,
            sections_per_request=section_count,
            concurrent_requests=concurrent_requests,
            iterations=iterations,
            total_benchmark_time_sec=round(total_bench_time, 4),
            max_active_workers=self.peak_active_workers,
            temp_cleanup_leaks=leaked_files,
            request_samples=all_req_samples,
            stats=stats,
        )

    def cleanup(self) -> None:
        """Purges the isolated benchmark temporary directory."""
        if os.path.exists(self.base_temp_dir):
            try:
                shutil.rmtree(self.base_temp_dir, ignore_errors=True)
            except Exception:
                pass


# ==============================================================================
# Console Formatting
# ==============================================================================

def format_scenario_table(summaries: List[ScenarioSummary], is_mock: bool = True) -> str:
    """Produces a clean text-based report table."""
    lines = []
    lines.append("=" * 105)
    header_title = "TTS PERFORMANCE BENCHMARK RESULTS (MOCKED SIMULATION)" if is_mock else "TTS PERFORMANCE BENCHMARK RESULTS (LIVE PROVIDER)"
    lines.append(f"{header_title:^105}")
    lines.append("=" * 105)
    lines.append(
        f"{'Scenario':<12} | {'Mode':<10} | {'Sec/Req':<7} | {'Concur':<6} | "
        f"{'Total Dur (s)':<13} | {'TTFA p50 (s)':<12} | {'Prov Lat p50':<12} | {'Peak Wkr':<8} | {'Leaks':<5}"
    )
    lines.append("-" * 105)

    has_small_samples = False

    for s in summaries:
        req_dur = s.stats["total_request_duration"]["p50"]
        ttfa = s.stats["time_to_first_audio"]["p50"]
        prov_lat = s.stats["provider_latency"]["p50"]
        if s.stats["provider_latency"]["small_sample_warning"]:
            has_small_samples = True

        lines.append(
            f"{s.scenario_name:<12} | {s.mode:<10} | {s.sections_per_request:<7} | {s.concurrent_requests:<6} | "
            f"{req_dur:<13.3f} | {ttfa:<12.3f} | {prov_lat:<12.3f} | {s.max_active_workers:<8} | {s.temp_cleanup_leaks:<5}"
        )

    lines.append("=" * 105)

    # Sequential vs Parallel Comparison
    parallel_map = {s.scenario_name: s for s in summaries if s.mode == "parallel"}
    sequential_map = {s.scenario_name: s for s in summaries if s.mode == "sequential"}

    lines.append("\n" + "=" * 80)
    lines.append("PARALLEL VS SEQUENTIAL SPEEDUP COMPARISON")
    lines.append("=" * 80)
    lines.append(f"{'Scenario':<12} | {'Sequential Dur':<16} | {'Parallel Dur':<16} | {'Speedup Factor':<15}")
    lines.append("-" * 80)

    for sc_name in parallel_map:
        if sc_name in sequential_map:
            seq_p50 = sequential_map[sc_name].stats["total_request_duration"]["p50"]
            par_p50 = parallel_map[sc_name].stats["total_request_duration"]["p50"]
            speedup = (seq_p50 / par_p50) if par_p50 > 0 else 1.0
            lines.append(f"{sc_name:<12} | {seq_p50:<16.3f} | {par_p50:<16.3f} | {speedup:<15.2f}x")

    lines.append("=" * 80)

    if has_small_samples:
        lines.append("\n[!] NOTE: Small sample size (N < 20) detected in some scenarios.")
        lines.append("    p95/p99 percentiles are approximations and should not be used for rigorous statistical bounds.")

    return "\n".join(lines)


# ==============================================================================
# CLI Entry Point
# ==============================================================================

SCENARIOS_DEF = {
    "A1": {"sections": 1, "concurrency": 1},
    "A": {"sections": 1, "concurrency": 1},
    "B": {"sections": 3, "concurrency": 1},
    "C": {"sections": 5, "concurrency": 1},
    "D": {"sections": 3, "concurrency": 3},
    "E": {"sections": 5, "concurrency": 3},
}

async def run_benchmark_suite(
    scenarios: List[str],
    modes: List[str],
    iterations: int,
    is_live: bool = False,
    mock_latency_ms: float = 80.0,
    mock_jitter_ms: float = 20.0,
    mock_failure_rate: float = 0.0,
    max_budget_credits: int = 500,
) -> List[ScenarioSummary]:
    """Executes the requested matrix of scenarios and modes."""
    # Live safety guard
    if is_live:
        load_environment()
        missing = validate_config(["GNANI_API_KEY"], raise_error=False)
        if missing:
            print("[ERROR] Cannot execute live benchmark: GNANI_API_KEY is not configured.", file=sys.stderr)
            sys.exit(1)

        from gnani.tts import GnaniTTSClient
        api_key = os.getenv("GNANI_API_KEY")
        real_client = GnaniTTSClient(api_key=api_key, timeout=8)
        live_client = LiveGnaniClientWrapper(real_client=real_client, max_budget_credits=max_budget_credits)
        runner = TTSBenchmarkRunner(mock_client=live_client)
    else:
        mock_client = MockGnaniTTSClient(
            base_latency_sec=mock_latency_ms / 1000.0,
            jitter_sec=mock_jitter_ms / 1000.0,
            failure_rate=mock_failure_rate,
        )
        runner = TTSBenchmarkRunner(mock_client=mock_client)

    summaries = []
    try:
        for sc_name in scenarios:
            cfg = SCENARIOS_DEF[sc_name]
            for mode in modes:
                summary = await runner.run_scenario(
                    scenario_name=f"Scenario {sc_name}",
                    section_count=cfg["sections"],
                    concurrent_requests=cfg["concurrency"],
                    iterations=iterations,
                    mode=mode,
                )
                summaries.append(summary)

        if is_live and isinstance(runner.mock_client, LiveGnaniClientWrapper):
            live_w = runner.mock_client
            print(f"\n[LIVE TELEMETRY] Completed {live_w.call_count} live provider call(s).")
            print(f"[LIVE TELEMETRY] HTTP Status: {live_w.last_status_code}")
            print(f"[LIVE TELEMETRY] Synthesized {live_w.total_chars_synthesized} characters.")
            print(f"[LIVE TELEMETRY] Audio Payload Size: {live_w.last_audio_bytes_len} bytes.")
            if live_w.credit_metadata_detected:
                print(f"[LIVE TELEMETRY] Credit / Quota metadata detected in response headers:")
                for hk, hv in live_w.credit_metadata_detected.items():
                    print(f"  • {hk}: {hv}")
            else:
                print("[LIVE TELEMETRY] No credit/quota headers exposed by provider in HTTP response.")
            print(f"[LIVE TELEMETRY] Response Headers (Sanitized): {dict(live_w.last_response_headers)}")
    finally:
        runner.cleanup()

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ARCH-01 Phase 6C TTS Performance Benchmark Harness"
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default="A,B,C,D,E",
        help="Comma-separated scenarios to run (default: A,B,C,D,E or A1)",
    )
    parser.add_argument(
        "--mode",
        choices=["parallel", "sequential", "both"],
        default="both",
        help="Execution mode (default: both)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=3,
        help="Number of iterations per scenario (default: 3)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Opt-in to live Gnani API provider (requires GNANI_API_KEY)",
    )
    parser.add_argument(
        "--max-credits",
        type=int,
        default=500,
        help="Hard cap on authorized live provider calls/credits (default: 500)",
    )
    parser.add_argument(
        "--mock-latency-ms",
        type=float,
        default=80.0,
        help="Simulated base provider latency in milliseconds (default: 80.0)",
    )
    parser.add_argument(
        "--mock-jitter-ms",
        type=float,
        default=20.0,
        help="Simulated provider latency jitter in milliseconds (default: 20.0)",
    )
    parser.add_argument(
        "--mock-failure-rate",
        type=float,
        default=0.0,
        help="Simulated provider failure probability (0.0 to 1.0, default: 0.0)",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default="",
        help="Optional path to write full JSON results report",
    )

    args = parser.parse_args()

    selected_scenarios = [s.strip().upper() for s in args.scenarios.split(",") if s.strip().upper() in SCENARIOS_DEF]
    if not selected_scenarios:
        selected_scenarios = ["A", "B", "C", "D", "E"]

    selected_modes = ["parallel", "sequential"] if args.mode == "both" else [args.mode]

    print(f"\n[ARCH-01 Phase 6C] Running TTS Performance Benchmark Harness...")
    print(f"• Scenarios  : {', '.join(selected_scenarios)}")
    print(f"• Modes      : {', '.join(selected_modes)}")
    print(f"• Iterations : {args.iterations}")
    print(f"• Provider   : {'LIVE GNANI API' if args.live else 'MOCKED PROVIDER SIMULATION'}")
    if args.live:
        print(f"• Budget Cap : {args.max_credits} credits (HARD LIMIT)")
    else:
        print(f"• Sim Latency: {args.mock_latency_ms} ms (±{args.mock_jitter_ms} ms jitter)")

    results = asyncio.run(
        run_benchmark_suite(
            scenarios=selected_scenarios,
            modes=selected_modes,
            iterations=args.iterations,
            is_live=args.live,
            mock_latency_ms=args.mock_latency_ms,
            mock_jitter_ms=args.mock_jitter_ms,
            mock_failure_rate=args.mock_failure_rate,
            max_budget_credits=args.max_credits,
        )
    )

    table_report = format_scenario_table(results, is_mock=not args.live)
    print("\n" + table_report)

    if args.json_output:
        import json
        out_path = os.path.abspath(args.json_output)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        serializable = [asdict(r) for r in results]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)
        print(f"\n[OK] Benchmark JSON results exported to: {out_path}")

if __name__ == "__main__":
    main()
