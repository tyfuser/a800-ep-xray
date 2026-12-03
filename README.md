# a800-ep-xray

**8-GPU NVIDIA A800 (400 GB/s NVLink) Fabric Doctor & MoE Expert-Parallel Straggler Visualizer.**

Interactive Explorer: **https://tyfuser.github.io/a800-ep-xray/**

## Why A800 Needs Its Own MoE Diagnostics

On **NVIDIA A800-SXM4-80GB**, NVLink is capped at **NV8** (`8 × 25 GB/s uni-dir = 200 GB/s uni / 400 GB/s bi-dir` per GPU) — **33% less** interconnect bandwidth than A100-SXM4 (`NV12`, 600 GB/s) and **55% less** than H100-SXM5 (`NV18`, 900 GB/s). When serving MoE models like DeepSeek-V3 or Qwen-MoE with **Expert Parallelism (EP8)**, two silent failure modes collide:

1. **AllToAll NV8 Saturation + Zipf Straggler Bubbles**: Under skewed expert routing (`α = 1.2–1.6`), Rank 0 absorbs 2.5–3.5× the mean token load, causing incast congestion on NV8 and straggler bubbles across the other 7 GPUs.
2. **Cross-NUMA NIC Affinity Asymmetry (`SYS` vs `NODE`)**: Real 8-GPU A800 SXM4 nodes often attach InfiniBand/RoCE NICs to NUMA 1 only, forcing GPU0–GPU3 across the CPU UPI/QPI link unless `NCCL_PXN_DISABLE=0` and `NCCL_NET_GDR_LEVEL=SYS` are configured.

## Real Hardware Measurements vs Analytical Modeling

We explicitly separate real single-node hardware telemetry from analytical 8-GPU MoE crossover modeling:

| Metric | Source | Value (`NVIDIA A800-SXM4-80GB`) |
| --- | --- | --- |
| Inter-GPU Fabric | **Real `nvidia-smi topo -m` & `nvlink -s`** | Full-mesh **NV8** (`8 × 25 GB/s` = 400 GB/s bi-dir) |
| GPU Hardware | **Real CUDA `cudaDeviceProp`** | 108 SMs, 81,920 MiB HBM2e, 1593 MHz, 5120-bit |
| HBM2e D2D (`float4` copy) | **Real CUDA probe (256 MiB × 20)** | **747.38 GB/s** (2039 GB/s theoretical bus) |
| PCIe Gen4 x16 Pinned H2D / D2H | **Real CUDA probe (128 MiB × 10)** | **25.40 GB/s** H2D / **25.92 GB/s** D2H |
| NIC-to-GPU Topology | **Real `nvidia-smi topo -m`** | GPU0–3 `SYS` (NUMA 0), GPU4–7 `NODE` (NUMA 1) |
| EP8 vs TP8 Layer Latency | **Analytical Simulator (`moe_model.py`)** | Zipf skew `α`, FP16 vs FP8 dispatch, A800/A100/H100 |

## Quick Start

```bash
pip install -e .

# 1. Run Fabric Doctor + MoE EP8/TP8 health check on real captured 8x A800-SXM4 topology
a800-ep-xray check --demo

# 2. Simulate DeepSeek-V3 / Qwen-MoE EP8 vs TP8 crossover under Zipf routing skew
a800-ep-xray simulate --gpu a800 --experts 64 --top-k 8 --skew 1.4 --dtype fp16
a800-ep-xray simulate --gpu a800 --experts 64 --top-k 8 --skew 1.4 --dtype fp8

# 3. Diagnose any live or saved `nvidia-smi topo -m` output
a800-ep-xray topo --file examples/a800_sxm4_8gpu_topo.txt
nvidia-smi topo -m | a800-ep-xray topo
```

## Standalone CUDA Bandwidth Micro-Probe

```bash
nvcc -O3 -std=c++17 cuda/probe_nvlink_p2p.cu -o probe_nvlink_p2p
CUDA_VISIBLE_DEVICES=0 ./probe_nvlink_p2p      # Safe single-GPU HBM2e + PCIe probe
./probe_nvlink_p2p --p2p                       # Full pairwise NVLink P2P matrix (idle node)
```

## License

MIT
