# Tegra unified-memory bandwidth reporting fix (sm_87 branch)

## Problem

On Tegra integrated GPUs (`cudaDevAttrIntegrated == 1`) CUDA reports the GPU
clock via `cudaDevAttrMemoryClockRate` (e.g. 1.53 GHz on Orin/Thor), so the
old `mem_bw_gbps = mem_clock * 2 * bus_width / 8` formula under-reports
effective DRAM bandwidth (~40 GB/s on Orin, ~97 GB/s on Thor). This can
misclassify the device in DFlash2 and skew memory-vs-issue heuristics.

## Change

`src/gpu/device.cpp` (`gpu::read`):

- honour `SEPPIA_MEM_BW_GBPS=<positive integer>` as an explicit override;
- otherwise, for integrated parts, use known platform effective bandwidth:
  - sm_87 (Orin): 204 GB/s
  - sm_101 / sm_110 / sm_121 (Thor / GB10 class): 273 GB/s

Non-integrated (discrete GPU) behaviour is unchanged.

## Deployment status

- This branch (`sm87-orin`) stores the patch for the 81.30 Orin deployment.
- The currently running 81.30 binary (`/var/opt/seppia/seppia`, v0.7.0
  prebuilt) does **not** contain this fix yet (`SEPPIA_MEM_BW_GBPS` absent).
- Before deploying, rebuild with the Orin build container / `orin` preset
  and A/B test DFlash2 decode/latency + memory headroom, because the Orin
  port previously tuned DFlash2 heuristics for the low-bandwidth estimate.
- Runtime escape hatch: `SEPPIA_MEM_BW_GBPS=40` restores the old heuristic
  input without rebuilding.
