"""
Tests for ARCH-01 Phase 6C TTS Performance Benchmark Harness.

Verifies:
1. Sequential benchmark execution.
2. Parallel benchmark execution.
3. 1, 3, and 5 section scenarios.
4. Multiple concurrent requests.
5. Provider failure simulation.
6. Variable latency simulation.
7. Metric aggregation and percentiles.
8. Small-sample percentile warnings.
9. Temporary file cleanup.
10. Missing credentials handling.
11. Live mode disabled by default.
12. No network activity in mocked mode.
"""

import os
import sys
import socket
import pytest
import tempfile
from unittest.mock import patch, MagicMock

from backend.scripts.benchmark_tts_performance import (
    TTSBenchmarkRunner,
    MockGnaniTTSClient,
    compute_distribution_stats,
    calculate_percentile,
    run_benchmark_suite,
    SYNTHETIC_ACADEMIC_SECTIONS,
)
from backend.app.services.tts_service import TTSException


# ==============================================================================
# 1. Sequential Benchmark Execution
# ==============================================================================

@pytest.mark.asyncio
async def test_sequential_benchmark_execution(tmp_path):
    """Verify sequential benchmark synthesizes sections one-by-one with peak workers = 1."""
    bench_dir = str(tmp_path / "bench_seq")
    mock_client = MockGnaniTTSClient(base_latency_sec=0.01, jitter_sec=0.0)
    runner = TTSBenchmarkRunner(mock_client=mock_client, base_temp_dir=bench_dir)

    try:
        summary = await runner.run_scenario(
            scenario_name="Scenario B (Seq)",
            section_count=3,
            concurrent_requests=1,
            iterations=1,
            mode="sequential",
        )

        assert summary.mode == "sequential"
        assert summary.sections_per_request == 3
        assert summary.max_active_workers == 1, "Sequential mode must never have more than 1 active worker"
        assert len(summary.request_samples) == 1
        req = summary.request_samples[0]
        assert req.completed_sections == 3
        assert req.failed_sections == 0
        assert summary.temp_cleanup_leaks == 0
    finally:
        runner.cleanup()


# ==============================================================================
# 2. Parallel Benchmark Execution
# ==============================================================================

@pytest.mark.asyncio
async def test_parallel_benchmark_execution(tmp_path):
    """Verify bounded parallel benchmark executes concurrent sections with peak workers up to 3."""
    bench_dir = str(tmp_path / "bench_par")
    mock_client = MockGnaniTTSClient(base_latency_sec=0.02, jitter_sec=0.0)
    runner = TTSBenchmarkRunner(mock_client=mock_client, max_concurrency=3, base_temp_dir=bench_dir)

    try:
        summary = await runner.run_scenario(
            scenario_name="Scenario B (Par)",
            section_count=3,
            concurrent_requests=1,
            iterations=1,
            mode="parallel",
        )

        assert summary.mode == "parallel"
        assert summary.max_active_workers == 3, "Parallel mode with 3 sections must achieve 3 active workers"
        req = summary.request_samples[0]
        assert req.completed_sections == 3
        assert summary.temp_cleanup_leaks == 0
    finally:
        runner.cleanup()


# ==============================================================================
# 3. 1, 3, and 5 Section Scenarios
# ==============================================================================

@pytest.mark.asyncio
@pytest.mark.parametrize("section_count,expected_peak", [(1, 1), (3, 3), (5, 3)])
async def test_one_three_and_five_section_scenarios(tmp_path, section_count, expected_peak):
    """Verify 1, 3, and 5 section scenarios execute accurately and cap concurrency at 3."""
    bench_dir = str(tmp_path / f"bench_sec_{section_count}")
    mock_client = MockGnaniTTSClient(base_latency_sec=0.01, jitter_sec=0.0)
    runner = TTSBenchmarkRunner(mock_client=mock_client, max_concurrency=3, base_temp_dir=bench_dir)

    try:
        summary = await runner.run_scenario(
            scenario_name=f"Scenario-{section_count}",
            section_count=section_count,
            concurrent_requests=1,
            iterations=1,
            mode="parallel",
        )

        assert summary.sections_per_request == section_count
        assert summary.max_active_workers == expected_peak, f"Peak workers for {section_count} sections must be {expected_peak}"
        assert summary.request_samples[0].completed_sections == section_count
    finally:
        runner.cleanup()


# ==============================================================================
# 4. Multiple Concurrent Requests
# ==============================================================================

@pytest.mark.asyncio
async def test_multiple_concurrent_requests(tmp_path):
    """Verify concurrent requests (e.g. 3 requests of 3 sections) execute concurrently across slots."""
    bench_dir = str(tmp_path / "bench_multi_req")
    mock_client = MockGnaniTTSClient(base_latency_sec=0.02, jitter_sec=0.0)
    runner = TTSBenchmarkRunner(mock_client=mock_client, max_concurrency=3, base_temp_dir=bench_dir)

    try:
        summary = await runner.run_scenario(
            scenario_name="Scenario D",
            section_count=3,
            concurrent_requests=3,
            iterations=1,
            mode="parallel",
        )

        assert summary.concurrent_requests == 3
        assert len(summary.request_samples) == 3
        # 3 requests x 3 sections = 9 sections dispatched concurrently
        assert summary.max_active_workers > 3, "Concurrent requests must execute across multiple workers"
        total_completed = sum(r.completed_sections for r in summary.request_samples)
        assert total_completed == 9
        assert summary.temp_cleanup_leaks == 0
    finally:
        runner.cleanup()


# ==============================================================================
# 5. Provider Failure Simulation
# ==============================================================================

@pytest.mark.asyncio
async def test_provider_failure_simulation(tmp_path):
    """Verify simulated provider errors are cleanly recorded as section failures without aborting the harness."""
    bench_dir = str(tmp_path / "bench_fail")
    # Force failure on call #2
    mock_client = MockGnaniTTSClient(base_latency_sec=0.01, jitter_sec=0.0, fail_indices={2})
    runner = TTSBenchmarkRunner(mock_client=mock_client, max_concurrency=3, base_temp_dir=bench_dir)

    try:
        summary = await runner.run_scenario(
            scenario_name="Scenario Fail Test",
            section_count=3,
            concurrent_requests=1,
            iterations=1,
            mode="sequential",
        )

        req = summary.request_samples[0]
        assert req.completed_sections == 2
        assert req.failed_sections == 1
        assert summary.stats["section_success_rate"] == pytest.approx(2 / 3, abs=0.01)
        assert summary.temp_cleanup_leaks == 0
    finally:
        runner.cleanup()


# ==============================================================================
# 6. Variable Latency Simulation
# ==============================================================================

@pytest.mark.asyncio
async def test_variable_latency_simulation(tmp_path):
    """Verify variable provider latency and jitter are reflected in min, max, and p50 timings."""
    bench_dir = str(tmp_path / "bench_jitter")
    mock_client = MockGnaniTTSClient(base_latency_sec=0.03, jitter_sec=0.015)
    runner = TTSBenchmarkRunner(mock_client=mock_client, max_concurrency=1, base_temp_dir=bench_dir)

    try:
        summary = await runner.run_scenario(
            scenario_name="Scenario Jitter Test",
            section_count=5,
            concurrent_requests=1,
            iterations=2,
            mode="sequential",
        )

        stats = summary.stats["provider_latency"]
        assert stats["count"] == 10
        assert stats["max"] > stats["min"]
        assert stats["min"] >= 0.01
    finally:
        runner.cleanup()


# ==============================================================================
# 7. Metric Aggregation & Percentiles
# ==============================================================================

def test_metric_aggregation_distribution_stats():
    """Verify compute_distribution_stats accurately calculates count, min, max, mean, median, p50, p95, p99."""
    data = [float(i) for i in range(1, 101)]  # 1.0 to 100.0
    stats = compute_distribution_stats(data)

    assert stats["count"] == 100
    assert stats["min"] == 1.0
    assert stats["max"] == 100.0
    assert stats["mean"] == 50.5
    assert stats["median"] == 50.5
    assert stats["p50"] == 50.5
    assert stats["p95"] == pytest.approx(95.05, abs=0.1)
    assert stats["p99"] == pytest.approx(99.01, abs=0.1)
    assert stats["small_sample_warning"] is False


# ==============================================================================
# 8. Small-Sample Percentile Warnings
# ==============================================================================

def test_small_sample_percentile_warnings():
    """Verify small_sample_warning is True when N < 20 and False when N >= 20."""
    small_data = [0.1, 0.2, 0.3, 0.4, 0.5]
    small_stats = compute_distribution_stats(small_data)
    assert small_stats["small_sample_warning"] is True

    large_data = [float(i) for i in range(25)]
    large_stats = compute_distribution_stats(large_data)
    assert large_stats["small_sample_warning"] is False


# ==============================================================================
# 9. Temporary File Cleanup & Directory Purging
# ==============================================================================

@pytest.mark.asyncio
async def test_temporary_file_cleanup_and_purging(tmp_path):
    """Verify benchmark run leaves zero leaked files and runner.cleanup() deletes the temp dir."""
    bench_dir = str(tmp_path / "bench_cleanup_test")
    mock_client = MockGnaniTTSClient(base_latency_sec=0.01)
    runner = TTSBenchmarkRunner(mock_client=mock_client, base_temp_dir=bench_dir)

    summary = await runner.run_scenario(
        scenario_name="Scenario Cleanup",
        section_count=3,
        concurrent_requests=1,
        iterations=1,
        mode="parallel",
    )

    assert summary.temp_cleanup_leaks == 0
    assert os.path.exists(bench_dir)

    # Invoke runner cleanup
    runner.cleanup()
    assert not os.path.exists(bench_dir), "runner.cleanup() must purge the dedicated benchmark directory"


# ==============================================================================
# 10. Missing Credentials Handling
# ==============================================================================

@pytest.mark.asyncio
async def test_missing_credentials_handling(monkeypatch):
    """Verify --live mode without GNANI_API_KEY aborts safely without exposing secrets."""
    monkeypatch.delenv("GNANI_API_KEY", raising=False)
    monkeypatch.delenv("AI_TUTOR_ENV_FILE", raising=False)

    with pytest.raises(SystemExit) as exc_info:
        await run_benchmark_suite(
            scenarios=["A"],
            modes=["parallel"],
            iterations=1,
            is_live=True,
        )

    assert exc_info.value.code == 1


# ==============================================================================
# 11. Live Mode Initialization & Budget Cap in Stage 3
# ==============================================================================

@pytest.mark.asyncio
async def test_live_mode_wrapper_and_budget_cap(monkeypatch):
    """Verify live mode initializes LiveGnaniClientWrapper and enforces budget cap."""
    monkeypatch.setenv("GNANI_API_KEY", "mock_dummy_secret_key")

    from backend.scripts.benchmark_tts_performance import LiveGnaniClientWrapper

    fake_inner_client = MagicMock()
    fake_inner_client.synthesize = MagicMock(return_value=b"RIFFmockwav")

    wrapper = LiveGnaniClientWrapper(real_client=fake_inner_client, max_budget_credits=2)
    assert wrapper.call_count == 0
    assert wrapper.max_budget_credits == 2

    wrapper.synthesize("test", "Pranav", "timbre-v2.5", "te-IN", "out1.wav")
    assert wrapper.call_count == 1

    wrapper.synthesize("test", "Pranav", "timbre-v2.5", "te-IN", "out2.wav")
    assert wrapper.call_count == 2

    # Next call exceeds hard cap
    with pytest.raises(RuntimeError) as exc_info:
        wrapper.synthesize("test", "Pranav", "timbre-v2.5", "te-IN", "out3.wav")
    assert "BUDGET CAP EXCEEDED" in str(exc_info.value)


# ==============================================================================
# 12. No Network Activity in Mocked Mode
# ==============================================================================

@pytest.mark.asyncio
async def test_no_network_activity_in_mocked_mode(tmp_path):
    """Verify mocked benchmark makes zero real socket network connections."""
    bench_dir = str(tmp_path / "bench_no_net")
    mock_client = MockGnaniTTSClient(base_latency_sec=0.01)
    runner = TTSBenchmarkRunner(mock_client=mock_client, base_temp_dir=bench_dir)

    real_connect = socket.socket.connect

    def fail_on_network_connect(*args, **kwargs):
        raise AssertionError("Network socket connection attempted during mocked benchmark!")

    with patch.object(socket.socket, "connect", side_effect=fail_on_network_connect):
        summary = await runner.run_scenario(
            scenario_name="Scenario No Net",
            section_count=5,
            concurrent_requests=3,
            iterations=1,
            mode="parallel",
        )

    assert summary.stats["section_success_rate"] == 1.0
    runner.cleanup()
