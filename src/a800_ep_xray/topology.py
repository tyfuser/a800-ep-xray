"""nvidia-smi topo -m parser, 8-GPU fabric doctor, and NCCL/NUMA remediation generator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# Real sanitized `nvidia-smi topo -m` captured from an 8x NVIDIA A800-SXM4-80GB node.
DEMO_A800_TOPO = """\tGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\tNIC0\tNIC1\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID
GPU0\t X \tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\tSYS\tSYS\t0-31,64-95\t0\t\tN/A
GPU1\tNV8\t X \tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\tSYS\tSYS\t0-31,64-95\t0\t\tN/A
GPU2\tNV8\tNV8\t X \tNV8\tNV8\tNV8\tNV8\tNV8\tSYS\tSYS\t0-31,64-95\t0\t\tN/A
GPU3\tNV8\tNV8\tNV8\t X \tNV8\tNV8\tNV8\tNV8\tSYS\tSYS\t0-31,64-95\t0\t\tN/A
GPU4\tNV8\tNV8\tNV8\tNV8\t X \tNV8\tNV8\tNV8\tNODE\tNODE\t32-63,96-127\t1\t\tN/A
GPU5\tNV8\tNV8\tNV8\tNV8\tNV8\t X \tNV8\tNV8\tNODE\tNODE\t32-63,96-127\t1\t\tN/A
GPU6\tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\t X \tNV8\tNODE\tNODE\t32-63,96-127\t1\t\tN/A
GPU7\tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\t X \tNODE\tNODE\t32-63,96-127\t1\t\tN/A
NIC0\tSYS\tSYS\tSYS\tSYS\tNODE\tNODE\tNODE\tNODE\t X \tPIX\t\t\t\t
NIC1\tSYS\tSYS\tSYS\tSYS\tNODE\tNODE\tNODE\tNODE\tPIX\t X \t\t\t\t

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks
"""

_NV_RE = re.compile(r"^NV(\d+)$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


@dataclass
class FabricDiagnostic:
    code: str
    severity: str  # "INFO", "WARNING", "CRITICAL"
    title: str
    detail: str
    remediation: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "code": self.code,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "remediation": list(self.remediation),
        }


@dataclass
class TopologyReport:
    gpus: List[str]
    nics: List[str]
    matrix: Dict[str, Dict[str, str]]
    cpu_affinity: Dict[str, str]
    numa_affinity: Dict[str, str]
    nvlink_counts: Dict[Tuple[str, str], int]
    inferred_fabric: str
    est_nvlink_bi_gbps: float
    diagnostics: List[FabricDiagnostic] = field(default_factory=list)
    recommended_env: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "gpus": self.gpus,
            "nics": self.nics,
            "matrix": self.matrix,
            "cpu_affinity": self.cpu_affinity,
            "numa_affinity": self.numa_affinity,
            "inferred_fabric": self.inferred_fabric,
            "est_nvlink_bi_gbps": self.est_nvlink_bi_gbps,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "recommended_env": self.recommended_env,
        }


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def parse_nvidia_smi_topo(text: str) -> TopologyReport:
    """Parse `nvidia-smi topo -m` output and run fabric health diagnostics."""
    cleaned = _strip_ansi(text)
    lines = [ln.rstrip() for ln in cleaned.splitlines() if ln.strip()]

    header_idx: Optional[int] = None
    col_headers: List[str] = []
    for idx, ln in enumerate(lines):
        tokens = ln.split()
        if tokens and tokens[0].startswith("GPU0"):
            header_idx = idx
            col_headers = tokens
            break

    if header_idx is None:
        raise ValueError("Could not find GPU0 header row in nvidia-smi topo -m output.")

    # Separate device columns (GPU*, NIC*) from trailing metadata columns (CPU Affinity, NUMA Affinity)
    device_cols: List[str] = []
    for tok in col_headers:
        if tok.startswith(("GPU", "NIC")):
            device_cols.append(tok)
        else:
            break

    gpus = [c for c in device_cols if c.startswith("GPU")]
    nics = [c for c in device_cols if c.startswith("NIC")]

    matrix: Dict[str, Dict[str, str]] = {}
    cpu_affinity: Dict[str, str] = {}
    numa_affinity: Dict[str, str] = {}

    for ln in lines[header_idx + 1 :]:
        if ln.startswith("Legend:") or ln.startswith("NIC Legend:"):
            break
        parts = ln.split()
        if not parts:
            continue
        row_name = parts[0]
        if row_name not in device_cols:
            continue
        vals = parts[1 : 1 + len(device_cols)]
        if len(vals) < len(device_cols):
            continue
        matrix[row_name] = {col: val for col, val in zip(device_cols, vals)}

        rest = parts[1 + len(device_cols) :]
        if row_name.startswith("GPU") and rest:
            cpu_affinity[row_name] = rest[0]
            if len(rest) >= 2:
                numa_affinity[row_name] = rest[1]

    nvlink_counts: Dict[Tuple[str, str], int] = {}
    gpu_non_nv_pairs: List[Tuple[str, str, str]] = []
    pcie_bounce_pairs: List[Tuple[str, str, str]] = []

    for i, g1 in enumerate(gpus):
        for g2 in gpus[i + 1 :]:
            link = matrix.get(g1, {}).get(g2, "")
            m = _NV_RE.match(link)
            if m:
                nvlink_counts[(g1, g2)] = int(m.group(1))
            else:
                gpu_non_nv_pairs.append((g1, g2, link))
                if link in ("SYS", "NODE", "PHB"):
                    pcie_bounce_pairs.append((g1, g2, link))

    # Infer NVLink fabric tier from median/min NVLink count across GPU pairs
    if nvlink_counts and not gpu_non_nv_pairs:
        min_links = min(nvlink_counts.values())
        max_links = max(nvlink_counts.values())
        if min_links == 8 and max_links == 8:
            inferred_fabric = "NVIDIA A800-SXM4 (NV8 NVSwitch, 400 GB/s bi-dir)"
            est_bi_gbps = 400.0
        elif min_links == 12 and max_links == 12:
            inferred_fabric = "NVIDIA A100-SXM4 (NV12 NVSwitch, 600 GB/s bi-dir)"
            est_bi_gbps = 600.0
        elif min_links >= 18:
            inferred_fabric = f"NVIDIA H100/H800-SXM (NV{min_links} NVSwitch, 900 GB/s bi-dir)"
            est_bi_gbps = 900.0
        else:
            inferred_fabric = f"NVLink Mesh (NV{min_links}..NV{max_links})"
            est_bi_gbps = min_links * 50.0
    elif nvlink_counts:
        min_links = min(nvlink_counts.values())
        inferred_fabric = f"Hybrid NVLink/PCIe (partial NV{min_links} + PCIe fallback)"
        est_bi_gbps = min_links * 50.0
    else:
        inferred_fabric = "PCIe-only Fabric (no GPU-to-GPU NVLink)"
        est_bi_gbps = 64.0

    diagnostics: List[FabricDiagnostic] = []
    recommended_env: Dict[str, str] = {}

    # Check 1: A800 NV8 bandwidth cap awareness
    if nvlink_counts and min(nvlink_counts.values()) == 8 and not gpu_non_nv_pairs:
        diagnostics.append(
            FabricDiagnostic(
                code="FAB-001",
                severity="INFO",
                title="A800 NV8 Full-Mesh Detected (400 GB/s bi-dir vs A100 600 GB/s)",
                detail=(
                    f"All {len(nvlink_counts)} GPU pairs use NV8 (8x 25 GB/s uni-dir = 200 GB/s uni / "
                    "400 GB/s bi-dir). MoE EP8 AllToAll dispatch hits NVLink saturation 1.5x earlier "
                    "than A100-SXM4 (NV12) and 2.25x earlier than H100-SXM5."
                ),
                remediation=[
                    "Prefer FP8/INT8 quantized AllToAll dispatch for MoE (halves NVLink payload).",
                    "Enable NVLink P2P explicitly: export NCCL_P2P_LEVEL=NVL",
                ],
            )
        )
        recommended_env["NCCL_P2P_LEVEL"] = "NVL"

    # Check 2: PCIe ACS / SYS bounce between GPUs
    if pcie_bounce_pairs:
        sample = ", ".join(f"{a}-{b}({t})" for a, b, t in pcie_bounce_pairs[:6])
        diagnostics.append(
            FabricDiagnostic(
                code="FAB-002",
                severity="CRITICAL",
                title="GPU-to-GPU PCIe Host/NUMA Bounce Detected (Possible PCIe ACS Enabled)",
                detail=(
                    f"{len(pcie_bounce_pairs)} GPU pairs traverse PHB/NODE/SYS ({sample}), "
                    "forcing peer traffic through the CPU root complex / UPI link instead of direct P2P."
                ),
                remediation=[
                    "Disable PCIe ACS on PCIe switches (BIOS or setpci) to restore direct P2P.",
                    "If P2P over PCIe hangs or degrades, test: export NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0",
                ],
            )
        )
        recommended_env["NCCL_P2P_LEVEL"] = "PHB"

    # Check 3: Cross-NUMA NIC asymmetry (common on 8-GPU A800 nodes where NICs sit on NUMA 1 only!)
    sys_nic_gpus: List[str] = []
    local_nic_gpus: List[str] = []
    if nics:
        for g in gpus:
            nic_links = [matrix.get(g, {}).get(nic, "") for nic in nics]
            if nic_links and all(lk == "SYS" for lk in nic_links):
                sys_nic_gpus.append(g)
            elif any(lk in ("PIX", "PXB", "PHB", "NODE") for lk in nic_links):
                local_nic_gpus.append(g)

    if sys_nic_gpus and local_nic_gpus:
        diagnostics.append(
            FabricDiagnostic(
                code="FAB-003",
                severity="WARNING",
                title="Cross-NUMA NIC Affinity Asymmetry Detected",
                detail=(
                    f"{', '.join(sys_nic_gpus)} reach all NICs ({', '.join(nics)}) over SYS (cross-NUMA QPI/UPI), "
                    f"while {', '.join(local_nic_gpus)} have local NUMA access. Multi-node MoE EP AllToAll "
                    "from SYS-attached GPUs will incur cross-socket latency and UPI contention."
                ),
                remediation=[
                    "Enable GPU Direct RDMA via NVLink proxy / PXN: export NCCL_NET_GDR_LEVEL=SYS",
                    "Enable NCCL PXN so NUMA-0 GPUs relay RDMA over NV8 to NUMA-1 GPUs: export NCCL_PXN_DISABLE=0",
                    "Pin rank CPU threads to each GPU's local NUMA node via numactl --cpunodebind=<numa>.",
                ],
            )
        )
        recommended_env["NCCL_NET_GDR_LEVEL"] = "SYS"
        recommended_env["NCCL_PXN_DISABLE"] = "0"

    # Check 4: NUMA pinning advice when multiple NUMA nodes are present
    unique_numas = sorted({v for v in numa_affinity.values() if v and v != "N/A"})
    if len(unique_numas) >= 2:
        numa_groups: Dict[str, List[str]] = {}
        for g in gpus:
            n = numa_affinity.get(g, "?")
            numa_groups.setdefault(n, []).append(g)
        group_str = "; ".join(f"NUMA {k}: {', '.join(v)}" for k, v in sorted(numa_groups.items()))
        diagnostics.append(
            FabricDiagnostic(
                code="FAB-004",
                severity="INFO",
                title="Dual-Socket NUMA Pinning Map Available",
                detail=f"Detected {len(unique_numas)} NUMA domains ({group_str}). Pinning PyTorch/vLLM workers prevents cross-socket H2D/D2H stalls.",
                remediation=[
                    "Use `numactl --cpunodebind=0` for NUMA-0 ranks and `numactl --cpunodebind=1` for NUMA-1 ranks.",
                    "Set `export OMP_NUM_THREADS=8` to avoid oversubscribing CPU cores across 8 ranks.",
                ],
            )
        )
        recommended_env["OMP_NUM_THREADS"] = "8"

    return TopologyReport(
        gpus=gpus,
        nics=nics,
        matrix=matrix,
        cpu_affinity=cpu_affinity,
        numa_affinity=numa_affinity,
        nvlink_counts=nvlink_counts,
        inferred_fabric=inferred_fabric,
        est_nvlink_bi_gbps=est_bi_gbps,
        diagnostics=diagnostics,
        recommended_env=recommended_env,
    )


def format_topology_report(report: TopologyReport, color: bool = True) -> str:
    """Format a TopologyReport for terminal display."""
    RST = "\033[0m" if color else ""
    BOLD = "\033[1m" if color else ""
    DIM = "\033[2m" if color else ""
    CYAN = "\033[36m" if color else ""
    GREEN = "\033[32m" if color else ""
    YELLOW = "\033[33m" if color else ""
    RED = "\033[31m" if color else ""

    lines: List[str] = [
        f"{BOLD}{CYAN}a800-ep-xray — 8-GPU NVLink / PCIe Fabric Doctor{RST}",
        f"{DIM}{'=' * 76}{RST}",
        f"  GPUs Detected  : {len(report.gpus)} ({', '.join(report.gpus)})",
        f"  NICs Detected  : {len(report.nics)} ({', '.join(report.nics) if report.nics else 'none'})",
        f"  Inferred Fabric: {BOLD}{report.inferred_fabric}{RST}",
        f"  Est. Bi-Dir BW : {GREEN}{report.est_nvlink_bi_gbps:.0f} GB/s per GPU{RST}",
        "",
        f"  {BOLD}Diagnostics ({len(report.diagnostics)}):{RST}",
    ]

    for diag in report.diagnostics:
        sc = RED if diag.severity == "CRITICAL" else (YELLOW if diag.severity == "WARNING" else CYAN)
        lines.append(f"    {sc}[{diag.severity}] {diag.code}{RST} {BOLD}{diag.title}{RST}")
        lines.append(f"      {diag.detail}")
        for rem in diag.remediation:
            lines.append(f"      {GREEN}→{RST} {rem}")

    if report.recommended_env:
        lines.append("")
        lines.append(f"  {BOLD}Recommended NCCL / Runtime Exports:{RST}")
        for k, v in report.recommended_env.items():
            lines.append(f"    export {k}={v}")

    lines.append(f"{DIM}{'=' * 76}{RST}")
    return "\n".join(lines) + "\n"
