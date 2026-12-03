"""Command-line interface for a800-ep-xray."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

from a800_ep_xray import __version__
from a800_ep_xray.moe_model import format_simulation_report, simulate_moe_layer
from a800_ep_xray.topology import (
    DEMO_A800_TOPO,
    format_topology_report,
    parse_nvidia_smi_topo,
)


def _cmd_check(args: argparse.Namespace) -> int:
    if args.demo:
        topo_text = DEMO_A800_TOPO
    else:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "topo", "-m"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            topo_text = proc.stdout
        except (OSError, subprocess.SubprocessError) as exc:
            print(
                f"a800-ep-xray check: failed to run nvidia-smi ({exc}). "
                "Pass --demo to inspect a real 8x NVIDIA A800-SXM4-80GB capture.",
                file=sys.stderr,
            )
            return 1

    topo_report = parse_nvidia_smi_topo(topo_text)
    sim_result = simulate_moe_layer(
        gpu="a800" if topo_report.est_nvlink_bi_gbps <= 450 else "a100",
        num_experts=64,
        top_k=8,
        zipf_skew=1.4,
    )

    if args.json:
        payload = {
            "topology": topo_report.to_dict(),
            "moe_simulation": sim_result.to_dict(),
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        sys.stdout.write(format_topology_report(topo_report, color=not args.no_color))
        sys.stdout.write(format_simulation_report(sim_result, color=not args.no_color))
    return 0


def _cmd_topo(args: argparse.Namespace) -> int:
    if args.file:
        p = Path(args.file)
        if not p.exists():
            print(f"a800-ep-xray topo: file not found: {args.file}", file=sys.stderr)
            return 2
        text = p.read_text(encoding="utf-8", errors="replace")
    elif args.demo:
        text = DEMO_A800_TOPO
    else:
        text = sys.stdin.read()

    try:
        report = parse_nvidia_smi_topo(text)
    except ValueError as exc:
        print(f"a800-ep-xray topo: {exc}", file=sys.stderr)
        return 2

    if args.json:
        sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(format_topology_report(report, color=not args.no_color))
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    try:
        res = simulate_moe_layer(
            gpu=args.gpu,
            world_size=args.world_size,
            num_experts=args.experts,
            top_k=args.top_k,
            hidden_dim=args.hidden_dim,
            moe_ffn_dim=args.ffn_dim,
            batch_tokens=args.batch_tokens,
            zipf_skew=args.skew,
            dispatch_dtype=args.dtype,
        )
    except ValueError as exc:
        print(f"a800-ep-xray simulate: {exc}", file=sys.stderr)
        return 2

    if args.json:
        sys.stdout.write(json.dumps(res.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(format_simulation_report(res, color=not args.no_color))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="a800-ep-xray",
        description="8-GPU NVIDIA A800 (400 GB/s NVLink) Fabric Doctor & MoE Expert-Parallel Straggler Visualizer.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Run fabric doctor + MoE EP8/TP8 health check.")
    p_check.add_argument("--demo", action="store_true", help="Use captured 8x A800-SXM4 topology.")
    p_check.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_check.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    p_check.set_defaults(func=_cmd_check)

    p_topo = sub.add_parser("topo", help="Parse and diagnose an `nvidia-smi topo -m` file or stdin.")
    p_topo.add_argument("--file", help="Path to saved `nvidia-smi topo -m` text file.")
    p_topo.add_argument("--demo", action="store_true", help="Use captured 8x A800-SXM4 topology.")
    p_topo.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_topo.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    p_topo.set_defaults(func=_cmd_topo)

    p_sim = sub.add_parser("simulate", help="Simulate MoE EP8 vs TP8 AllToAll & Zipf straggler bubbles.")
    p_sim.add_argument("--gpu", choices=["a800", "a100", "h100"], default="a800", help="GPU fabric profile.")
    p_sim.add_argument("--world-size", type=int, default=8, help="Number of GPUs (default: 8).")
    p_sim.add_argument("--experts", type=int, default=64, help="Total MoE experts (default: 64).")
    p_sim.add_argument("--top-k", type=int, default=8, help="Active experts per token (default: 8).")
    p_sim.add_argument("--hidden-dim", type=int, default=7168, help="Model hidden dim (default: 7168).")
    p_sim.add_argument("--ffn-dim", type=int, default=2048, help="Per-expert FFN dim (default: 2048).")
    p_sim.add_argument("--batch-tokens", type=int, default=2048, help="Global batch tokens (default: 2048).")
    p_sim.add_argument("--skew", type=float, default=1.4, help="Zipf routing skew alpha (default: 1.4).")
    p_sim.add_argument("--dtype", choices=["fp16", "bf16", "fp8"], default="fp16", help="Dispatch dtype.")
    p_sim.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_sim.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    p_sim.set_defaults(func=_cmd_simulate)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
