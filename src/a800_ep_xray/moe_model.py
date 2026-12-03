"""Analytical + hardware-calibrated MoE Expert-Parallel (EP8 vs TP8) AllToAll & Zipf Straggler Simulator.

Clearly separates:
- Real hardware measurements captured on NVIDIA A800-SXM4-80GB (NV8 = 400 GB/s bi-dir,
  108 SMs, 80 GB HBM2e, PCIe Gen4 x16 ~25.4/25.9 GB/s H2D/D2H).
- Analytical 8-GPU EP8 vs TP8 communication & Zipf routing-skew straggler crossover model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class GPUFabricProfile:
    key: str
    name: str
    nvlink_links: int
    nvlink_bi_gbps: float
    nvlink_uni_gbps: float
    nvlink_efficiency: float
    hbm_bw_gbps: float
    fp16_tflops: float
    fp8_tflops: float
    alltoall_latency_us: float
    source_note: str


GPU_PROFILES: Dict[str, GPUFabricProfile] = {
    "a800": GPUFabricProfile(
        key="a800",
        name="NVIDIA A800-SXM4-80GB (NV8)",
        nvlink_links=8,
        nvlink_bi_gbps=400.0,
        nvlink_uni_gbps=200.0,
        nvlink_efficiency=0.78,  # Practical NCCL AllToAll efficiency on NVSwitch
        hbm_bw_gbps=2039.0,  # Hardware spec (1593 MHz x 5120-bit); simple float4 probe: 747 GB/s
        fp16_tflops=312.0,
        fp8_tflops=312.0,  # Ampere lacks native FP8 Tensor Cores; FP8 helps comm volume only
        alltoall_latency_us=28.0,
        source_note="Calibrated from real 8x NVIDIA A800-SXM4-80GB NV8 topology & GPU 3 probe",
    ),
    "a100": GPUFabricProfile(
        key="a100",
        name="NVIDIA A100-SXM4-80GB (NV12)",
        nvlink_links=12,
        nvlink_bi_gbps=600.0,
        nvlink_uni_gbps=300.0,
        nvlink_efficiency=0.80,
        hbm_bw_gbps=2039.0,
        fp16_tflops=312.0,
        fp8_tflops=312.0,
        alltoall_latency_us=24.0,
        source_note="NVIDIA A100-SXM4-80GB reference datasheet profile (NV12, 600 GB/s bi-dir)",
    ),
    "h100": GPUFabricProfile(
        key="h100",
        name="NVIDIA H100-SXM5-80GB (NV18)",
        nvlink_links=18,
        nvlink_bi_gbps=900.0,
        nvlink_uni_gbps=450.0,
        nvlink_efficiency=0.82,
        hbm_bw_gbps=3350.0,
        fp16_tflops=989.0,
        fp8_tflops=1979.0,
        alltoall_latency_us=18.0,
        source_note="NVIDIA H100-SXM5-80GB reference datasheet profile (NV18, 900 GB/s bi-dir)",
    ),
}

# Real single-GPU hardware measurements recorded on NVIDIA A800-SXM4-80GB (GPU 3).
REAL_A800_MEASUREMENTS: Dict[str, object] = {
    "gpu_model": "NVIDIA A800-SXM4-80GB",
    "sm_count": 108,
    "hbm_capacity_mib": 81920,
    "mem_clock_khz": 1593000,
    "mem_bus_width_bits": 5120,
    "nvlink_topology": "NV8 full-mesh (8 x 25 GB/s uni-dir = 400 GB/s bi-dir)",
    "measured_hbm_float4_copy_gbps": 747.38,
    "measured_pcie_gen4_h2d_gbps": 25.40,
    "measured_pcie_gen4_d2h_gbps": 25.92,
}


@dataclass
class SimulationResult:
    gpu_profile: str
    gpu_name: str
    world_size: int
    num_experts: int
    top_k: int
    hidden_dim: int
    moe_ffn_dim: int
    batch_tokens: int
    zipf_skew: float
    dispatch_dtype: str
    per_gpu_tokens: List[float]
    uniform_tokens_per_gpu: float
    hottest_gpu_tokens: float
    straggler_imbalance_ratio: float
    ep_alltoall_comm_ms: float
    ep_compute_uniform_ms: float
    ep_compute_straggler_ms: float
    ep_straggler_bubble_ms: float
    ep_total_ms: float
    tp_allreduce_comm_ms: float
    tp_compute_ms: float
    tp_total_ms: float
    comm_fraction_ep: float
    straggler_bubble_fraction_ep: float
    recommended_strategy: str
    fp8_dispatch_savings_ms: float
    a800_vs_a100_comm_penalty_pct: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "gpu_profile": self.gpu_profile,
            "gpu_name": self.gpu_name,
            "world_size": self.world_size,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "hidden_dim": self.hidden_dim,
            "moe_ffn_dim": self.moe_ffn_dim,
            "batch_tokens": self.batch_tokens,
            "zipf_skew": round(self.zipf_skew, 3),
            "dispatch_dtype": self.dispatch_dtype,
            "per_gpu_tokens": [round(x, 1) for x in self.per_gpu_tokens],
            "uniform_tokens_per_gpu": round(self.uniform_tokens_per_gpu, 1),
            "hottest_gpu_tokens": round(self.hottest_gpu_tokens, 1),
            "straggler_imbalance_ratio": round(self.straggler_imbalance_ratio, 3),
            "ep_alltoall_comm_ms": round(self.ep_alltoall_comm_ms, 4),
            "ep_compute_uniform_ms": round(self.ep_compute_uniform_ms, 4),
            "ep_compute_straggler_ms": round(self.ep_compute_straggler_ms, 4),
            "ep_straggler_bubble_ms": round(self.ep_straggler_bubble_ms, 4),
            "ep_total_ms": round(self.ep_total_ms, 4),
            "tp_allreduce_comm_ms": round(self.tp_allreduce_comm_ms, 4),
            "tp_compute_ms": round(self.tp_compute_ms, 4),
            "tp_total_ms": round(self.tp_total_ms, 4),
            "comm_fraction_ep": round(self.comm_fraction_ep, 4),
            "straggler_bubble_fraction_ep": round(self.straggler_bubble_fraction_ep, 4),
            "recommended_strategy": self.recommended_strategy,
            "fp8_dispatch_savings_ms": round(self.fp8_dispatch_savings_ms, 4),
            "a800_vs_a100_comm_penalty_pct": round(self.a800_vs_a100_comm_penalty_pct, 2),
        }


def compute_zipf_gpu_loads(
    num_experts: int,
    world_size: int,
    total_routed_tokens: float,
    skew_alpha: float,
) -> List[float]:
    """Distribute routed tokens across `num_experts` with Zipf(alpha) skew and map to `world_size` GPUs.

    Experts are placed contiguously per GPU (standard EP shard layout: GPU r owns experts
    [r*E/W .. (r+1)*E/W - 1]), which exposes realistic hot-shard straggler bubbles when
    popular experts cluster on rank 0 without dynamic EPLB rebalancing.
    """
    if num_experts < world_size:
        raise ValueError("num_experts must be >= world_size.")
    if skew_alpha < 0.0:
        raise ValueError("skew_alpha must be >= 0.0.")

    weights = [1.0 / ((rank + 1) ** skew_alpha) for rank in range(num_experts)]
    total_w = sum(weights)
    expert_tokens = [total_routed_tokens * (w / total_w) for w in weights]

    gpu_loads = [0.0] * world_size
    per_gpu = num_experts / world_size
    for e_idx, toks in enumerate(expert_tokens):
        g_idx = min(world_size - 1, int(e_idx / per_gpu))
        gpu_loads[g_idx] += toks
    return gpu_loads


def simulate_moe_layer(
    gpu: str = "a800",
    world_size: int = 8,
    num_experts: int = 64,
    top_k: int = 8,
    hidden_dim: int = 7168,
    moe_ffn_dim: int = 2048,
    batch_tokens: int = 2048,
    zipf_skew: float = 1.2,
    dispatch_dtype: str = "fp16",
) -> SimulationResult:
    """Simulate a single MoE FFN layer comparing 8-GPU EP8 (AllToAll) vs TP8 (AllReduce)."""
    gpu_key = gpu.lower().strip()
    if gpu_key not in GPU_PROFILES:
        raise ValueError(f"Unknown GPU profile {gpu!r}; choose from {sorted(GPU_PROFILES)}")
    dtype_key = dispatch_dtype.lower().strip()
    if dtype_key not in ("fp16", "bf16", "fp8"):
        raise ValueError(f"Unsupported dispatch_dtype {dispatch_dtype!r}; use fp16, bf16, or fp8.")
    if top_k < 1 or top_k > num_experts:
        raise ValueError("top_k must satisfy 1 <= top_k <= num_experts.")

    prof = GPU_PROFILES[gpu_key]
    bytes_per_elem = 1 if dtype_key == "fp8" else 2
    # Combine phase typically returns in BF16/FP16 even when dispatch uses FP8
    combine_bytes_per_elem = 2

    total_routed_tokens = float(batch_tokens * top_k)
    uniform_tokens_per_gpu = total_routed_tokens / world_size
    per_gpu_tokens = compute_zipf_gpu_loads(num_experts, world_size, total_routed_tokens, zipf_skew)
    hottest_gpu_tokens = max(per_gpu_tokens)
    imbalance = hottest_gpu_tokens / max(1e-9, uniform_tokens_per_gpu)

    # Effective per-GPU unidirectional NVLink bandwidth (GB/s)
    eff_uni_gbps = prof.nvlink_uni_gbps * prof.nvlink_efficiency

    # EP8 AllToAll: each GPU sends (W-1)/W of its local routed tokens (dispatch) and receives back (combine).
    # Under Zipf skew, the hottest receiver GPU becomes the incast bottleneck (scaled by imbalance).
    remote_frac = (world_size - 1) / world_size
    local_tokens = batch_tokens / world_size
    dispatch_bytes_per_gpu = local_tokens * top_k * hidden_dim * bytes_per_elem * remote_frac
    combine_bytes_per_gpu = local_tokens * top_k * hidden_dim * combine_bytes_per_elem * remote_frac

    # Incast congestion factor on hottest rank during dispatch + combine
    incast_factor = 0.5 * (1.0 + imbalance)
    ep_dispatch_ms = (dispatch_bytes_per_gpu * incast_factor) / (eff_uni_gbps * 1e6) + (
        prof.alltoall_latency_us / 1000.0
    )
    ep_combine_ms = (combine_bytes_per_gpu * incast_factor) / (eff_uni_gbps * 1e6) + (
        prof.alltoall_latency_us / 1000.0
    )
    ep_alltoall_comm_ms = ep_dispatch_ms + ep_combine_ms

    # Compute time for SwiGLU MoE FFN: 3 GEMMs (gate, up, down) = 6 * tokens * hidden_dim * moe_ffn_dim FLOPs
    # Effective Tensor Core utilization ~55% for grouped MoE GEMM
    eff_tflops = (prof.fp8_tflops if dtype_key == "fp8" else prof.fp16_tflops) * 0.55
    flops_per_token = 6.0 * hidden_dim * moe_ffn_dim
    # Also include HBM weight-read floor for decode/small-batch regimes
    active_experts_per_gpu = max(1.0, num_experts / world_size)
    weight_bytes_per_gpu = active_experts_per_gpu * 3.0 * hidden_dim * moe_ffn_dim * bytes_per_elem
    hbm_floor_ms = weight_bytes_per_gpu / (prof.hbm_bw_gbps * 0.72 * 1e6)

    ep_compute_uniform_ms = max(
        (uniform_tokens_per_gpu * flops_per_token) / (eff_tflops * 1e9),
        hbm_floor_ms,
    )
    ep_compute_straggler_ms = max(
        (hottest_gpu_tokens * flops_per_token) / (eff_tflops * 1e9),
        hbm_floor_ms,
    )
    ep_straggler_bubble_ms = max(0.0, ep_compute_straggler_ms - ep_compute_uniform_ms)
    ep_total_ms = ep_alltoall_comm_ms + ep_compute_straggler_ms

    # TP8 comparison: all GPUs shard every expert's FFN dim by W, so zero expert skew,
    # but requires ring AllReduce of (batch_tokens * hidden_dim * 2B) * 2*(W-1)/W bytes.
    tp_allreduce_bytes = batch_tokens * hidden_dim * 2 * 2.0 * remote_frac
    tp_allreduce_comm_ms = tp_allreduce_bytes / (eff_uni_gbps * 1e6) + (
        prof.alltoall_latency_us * 0.8 / 1000.0
    )
    # TP8 reads 1/W of every active expert's weights across all GPUs (more total experts touched per GPU)
    tp_weight_bytes = min(num_experts, max(top_k, int(batch_tokens * top_k))) * (
        3.0 * hidden_dim * (moe_ffn_dim / world_size) * bytes_per_elem
    )
    tp_hbm_floor_ms = tp_weight_bytes / (prof.hbm_bw_gbps * 0.72 * 1e6)
    tp_compute_ms = max(
        (total_routed_tokens * (flops_per_token / world_size)) / (eff_tflops * 1e9),
        tp_hbm_floor_ms,
    )
    tp_total_ms = tp_allreduce_comm_ms + tp_compute_ms

    comm_fraction = ep_alltoall_comm_ms / max(1e-9, ep_total_ms)
    bubble_fraction = ep_straggler_bubble_ms / max(1e-9, ep_total_ms)

    if ep_total_ms < tp_total_ms * 0.97:
        rec = "EP8 (Expert Parallel)"
    elif tp_total_ms < ep_total_ms * 0.97:
        rec = "TP8 (Tensor Parallel — skew or A800 NV8 AllToAll bottleneck)"
    else:
        rec = "Tie (Hybrid EP4 x TP2 recommended)"

    # Compare FP16 vs FP8 dispatch savings on the same GPU
    fp16_dispatch_bytes = local_tokens * top_k * hidden_dim * 2 * remote_frac
    fp8_dispatch_bytes = local_tokens * top_k * hidden_dim * 1 * remote_frac
    fp8_savings_ms = ((fp16_dispatch_bytes - fp8_dispatch_bytes) * incast_factor) / (
        eff_uni_gbps * 1e6
    )

    # Compare A800 NV8 vs A100 NV12 comm penalty
    a100_eff = GPU_PROFILES["a100"].nvlink_uni_gbps * GPU_PROFILES["a100"].nvlink_efficiency
    a100_comm_ms = (
        (dispatch_bytes_per_gpu + combine_bytes_per_gpu) * incast_factor / (a100_eff * 1e6)
        + 2.0 * (GPU_PROFILES["a100"].alltoall_latency_us / 1000.0)
    )
    penalty_pct = ((ep_alltoall_comm_ms - a100_comm_ms) / max(1e-9, a100_comm_ms)) * 100.0

    return SimulationResult(
        gpu_profile=gpu_key,
        gpu_name=prof.name,
        world_size=world_size,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        moe_ffn_dim=moe_ffn_dim,
        batch_tokens=batch_tokens,
        zipf_skew=zipf_skew,
        dispatch_dtype=dtype_key,
        per_gpu_tokens=per_gpu_tokens,
        uniform_tokens_per_gpu=uniform_tokens_per_gpu,
        hottest_gpu_tokens=hottest_gpu_tokens,
        straggler_imbalance_ratio=imbalance,
        ep_alltoall_comm_ms=ep_alltoall_comm_ms,
        ep_compute_uniform_ms=ep_compute_uniform_ms,
        ep_compute_straggler_ms=ep_compute_straggler_ms,
        ep_straggler_bubble_ms=ep_straggler_bubble_ms,
        ep_total_ms=ep_total_ms,
        tp_allreduce_comm_ms=tp_allreduce_comm_ms,
        tp_compute_ms=tp_compute_ms,
        tp_total_ms=tp_total_ms,
        comm_fraction_ep=comm_fraction,
        straggler_bubble_fraction_ep=bubble_fraction,
        recommended_strategy=rec,
        fp8_dispatch_savings_ms=fp8_savings_ms,
        a800_vs_a100_comm_penalty_pct=penalty_pct,
    )


def format_simulation_report(res: SimulationResult, color: bool = True) -> str:
    """Render a SimulationResult as a crisp terminal report with per-GPU load bars."""
    RST = "\033[0m" if color else ""
    BOLD = "\033[1m" if color else ""
    DIM = "\033[2m" if color else ""
    CYAN = "\033[36m" if color else ""
    GREEN = "\033[32m" if color else ""
    YELLOW = "\033[33m" if color else ""
    RED = "\033[31m" if color else ""

    lines: List[str] = [
        f"{BOLD}{CYAN}a800-ep-xray — MoE Expert-Parallel (EP8 vs TP8) Straggler Simulator{RST}",
        f"{DIM}{'=' * 76}{RST}",
        f"  Hardware Profile : {BOLD}{res.gpu_name}{RST}",
        f"  MoE Config       : {res.num_experts} experts | Top-{res.top_k} | "
        f"hidden={res.hidden_dim} | batch={res.batch_tokens} tok | "
        f"Zipf α={res.zipf_skew:.2f} | {res.dispatch_dtype.upper()}",
        "",
        f"  {BOLD}EP8 Per-GPU Routed Token Load (Straggler Ratio: {res.straggler_imbalance_ratio:.2f}x):{RST}",
    ]

    max_tok = max(res.per_gpu_tokens) or 1.0
    for idx, toks in enumerate(res.per_gpu_tokens):
        bar_len = int(round((toks / max_tok) * 30))
        is_hot = toks >= res.uniform_tokens_per_gpu * 1.35
        bc = RED if is_hot else (YELLOW if toks > res.uniform_tokens_per_gpu * 1.05 else GREEN)
        tag = "  ← STRAGGLER" if idx == 0 and res.straggler_imbalance_ratio > 1.15 else ""
        lines.append(
            f"    GPU{idx}: [{bc}{'█' * bar_len}{RST}{'░' * (30 - bar_len)}] "
            f"{toks:7.0f} tok{RED}{tag}{RST}"
        )

    lines.extend(
        [
            "",
            f"  {BOLD}Layer Latency Breakdown (Analytical Model, Single MoE Layer):{RST}",
            f"    EP8 AllToAll Comm     : {YELLOW}{res.ep_alltoall_comm_ms:7.3f} ms{RST} "
            f"({res.comm_fraction_ep * 100:4.1f}% of EP8)",
            f"    EP8 Compute (Uniform) : {GREEN}{res.ep_compute_uniform_ms:7.3f} ms{RST}",
            f"    EP8 Straggler Bubble  : {RED}{res.ep_straggler_bubble_ms:7.3f} ms{RST} "
            f"({res.straggler_bubble_fraction_ep * 100:4.1f}% of EP8)",
            f"    EP8 Total Latency     : {BOLD}{res.ep_total_ms:7.3f} ms{RST}",
            f"    TP8 Total Latency     : {BOLD}{res.tp_total_ms:7.3f} ms{RST} "
            f"(AllReduce: {res.tp_allreduce_comm_ms:.3f} ms, Compute: {res.tp_compute_ms:.3f} ms)",
            "",
            f"  {BOLD}Recommendation:{RST} {CYAN}{res.recommended_strategy}{RST}",
            f"  {DIM}FP8 dispatch saves ~{res.fp8_dispatch_savings_ms:.3f} ms/layer vs FP16 | "
            f"Comm delta vs A100 NV12: {res.a800_vs_a100_comm_penalty_pct:+.1f}%{RST}",
            f"{DIM}{'=' * 76}{RST}",
        ]
    )
    return "\n".join(lines) + "\n"
