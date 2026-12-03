"""Comprehensive pytest suite for a800-ep-xray."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from a800_ep_xray.cli import main
from a800_ep_xray.moe_model import (
    GPU_PROFILES,
    compute_zipf_gpu_loads,
    format_simulation_report,
    simulate_moe_layer,
)
from a800_ep_xray.topology import (
    DEMO_A800_TOPO,
    format_topology_report,
    parse_nvidia_smi_topo,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_parse_real_a800_nv8_topology_and_numa_asymmetry() -> None:
    report = parse_nvidia_smi_topo(DEMO_A800_TOPO)
    assert len(report.gpus) == 8
    assert report.nics == ["NIC0", "NIC1"]
    assert report.est_nvlink_bi_gbps == 400.0
    assert "A800" in report.inferred_fabric
    assert all(cnt == 8 for cnt in report.nvlink_counts.values())

    codes = {d.code for d in report.diagnostics}
    assert "FAB-001" in codes  # A800 NV8 400 GB/s awareness
    assert "FAB-003" in codes  # Cross-NUMA NIC asymmetry (GPU0-3 SYS vs GPU4-7 NODE)
    assert "FAB-004" in codes  # Dual-socket NUMA pinning map
    assert report.recommended_env["NCCL_P2P_LEVEL"] == "NVL"
    assert report.recommended_env["NCCL_PXN_DISABLE"] == "0"

    rendered = format_topology_report(report, color=False)
    assert "FAB-003" in rendered
    assert "export NCCL_PXN_DISABLE=0" in rendered


def test_detect_pcie_acs_bounce_topology() -> None:
    broken = (EXAMPLES_DIR / "broken_pcie_acs_topo.txt").read_text(encoding="utf-8")
    report = parse_nvidia_smi_topo(broken)
    assert len(report.gpus) == 4
    codes = {d.code for d in report.diagnostics}
    assert "FAB-002" in codes
    assert any(d.severity == "CRITICAL" for d in report.diagnostics)


def test_zipf_gpu_loads_uniform_vs_skewed() -> None:
    uniform = compute_zipf_gpu_loads(64, 8, 8000.0, skew_alpha=0.0)
    assert all(x == pytest.approx(1000.0) for x in uniform)

    skewed = compute_zipf_gpu_loads(64, 8, 8000.0, skew_alpha=1.4)
    assert sum(skewed) == pytest.approx(8000.0)
    assert skewed[0] > skewed[-1] * 3.0


def test_moe_simulation_a800_vs_a100_vs_h100_and_fp8() -> None:
    a800_fp16 = simulate_moe_layer(
        gpu="a800", num_experts=64, top_k=8, batch_tokens=2048, zipf_skew=1.4, dispatch_dtype="fp16"
    )
    a800_fp8 = simulate_moe_layer(
        gpu="a800", num_experts=64, top_k=8, batch_tokens=2048, zipf_skew=1.4, dispatch_dtype="fp8"
    )
    a100_fp16 = simulate_moe_layer(
        gpu="a100", num_experts=64, top_k=8, batch_tokens=2048, zipf_skew=1.4, dispatch_dtype="fp16"
    )
    h100_fp16 = simulate_moe_layer(
        gpu="h100", num_experts=64, top_k=8, batch_tokens=2048, zipf_skew=1.4, dispatch_dtype="fp16"
    )

    # A800 (400 GB/s) has strictly higher AllToAll comm time than A100 (600 GB/s) and H100 (900 GB/s)
    assert a800_fp16.ep_alltoall_comm_ms > a100_fp16.ep_alltoall_comm_ms > h100_fp16.ep_alltoall_comm_ms
    assert a800_fp16.a800_vs_a100_comm_penalty_pct > 40.0

    # FP8 dispatch reduces AllToAll comm time vs FP16
    assert a800_fp8.ep_alltoall_comm_ms < a800_fp16.ep_alltoall_comm_ms
    assert a800_fp16.fp8_dispatch_savings_ms > 0

    # High skew produces a clear straggler bubble
    assert a800_fp16.straggler_imbalance_ratio > 2.0
    assert a800_fp16.ep_straggler_bubble_ms > 0

    txt = format_simulation_report(a800_fp16, color=False)
    assert "STRAGGLER" in txt
    assert "EP8 AllToAll Comm" in txt
    assert set(GPU_PROFILES.keys()) == {"a800", "a100", "h100"}


def test_cli_check_simulate_and_topo(capsys: pytest.CaptureFixture[str]) -> None:
    rc_check = main(["check", "--demo", "--no-color"])
    assert rc_check == 0
    out_check = capsys.readouterr().out
    assert "A800-SXM4" in out_check
    assert "FAB-003" in out_check

    rc_sim = main(
        ["simulate", "--gpu", "a800", "--experts", "64", "--top-k", "8", "--skew", "1.4", "--json"]
    )
    assert rc_sim == 0
    sim_data = json.loads(capsys.readouterr().out)
    assert sim_data["gpu_profile"] == "a800"
    assert sim_data["num_experts"] == 64
    assert sim_data["straggler_imbalance_ratio"] > 2.0

    rc_topo = main(
        ["topo", "--file", str(EXAMPLES_DIR / "a800_sxm4_8gpu_topo.txt"), "--json"]
    )
    assert rc_topo == 0
    topo_data = json.loads(capsys.readouterr().out)
    assert len(topo_data["gpus"]) == 8
    assert topo_data["est_nvlink_bi_gbps"] == 400.0
