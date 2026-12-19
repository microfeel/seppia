# Seppia v0.7.0 vs v0.6.4 on NVIDIA DRIVE Orin (`sm_87`, 32 GB Unified Memory) — 8-Group A/B Benchmark & Tuning Report

- **Date**: 2026-12-16
- **Hardware**: NVIDIA DRIVE Orin (`Tegra234 / sm_87`, 16 SMs, `28.73 GiB` usable unified RAM, `Swap = 0`, Linux `5.15` with native `io_uring`)
- **Model**: `Qwen4-35B-A3B` (`UD-IQ4_XS` shard-1 `19.11 GiB` + external `IQ4_NL` PLE shard-2 `10.73 GiB` + `mmproj-BF16` loaded as `vision=int8`, `256K` context `kv=seal4`)
- **External Drafter Tested**: `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` (`753.7 MiB` BF16 safetensors, auto-quantized to `int8`, `heap=358.8 MiB`)
- **Methodology**: Deterministic `temperature=0.0, seed=42, stream=True, reasoning_effort="none"` (plus separate `reasoning_effort="medium"` verification). Every Cold run executes `sync && echo 3 > /proc/sys/vm/drop_caches` beforehand.

---

## 1. Executive Summary

Recommended configuration (**C1**): `seppia v0.7.0` + `DFlash2-Agent` + `--ple-io direct --ple-cache 512mb --draft-tokens 6 --quant kv=seal4,vision=int8 --thinking-answer-reserve 512 --thinking-loop-guard on`.

Compared against the `v0.6.4` (`MTP + buffered mmap PLE`) baseline:
- **Cold 4-task weighted decode**: `58.48 → 81.55 tok/s` (**+39.4%**; arithmetic mean `61.34 → 92.01`, **+50.0%**)
- **Warm 4-task weighted decode**: `75.33 → 91.38 tok/s` (**+21.3%**; arithmetic mean `78.81 → 102.84`, **+30.5%**) — all 4 domains improved with zero Chinese regression:
  - Agent JSON: `81.69 → 133.52 tok/s` (**+63.4%**)
  - Python Code: `100.61 → 133.24 tok/s` (**+32.4%**)
  - Math Reasoning: `77.97 → 87.05 tok/s` (**+11.6%**)
  - Chinese Long-form Analysis: `54.96 → 57.55 tok/s` (**+4.7%**)
- **Long Context (`moe_mma=ON` + Ampere 3-stage `cp.async` GQA)**:
  - **64K (63,188 tok)**: Prefill `1409.3 → 1775.8 tok/s` (`44.84s → 35.58s`, **-20.7% TTFT**); T1/T2 decode `65.2/68.5 → 100.8/117.8 tok/s` (`99.86%` prefix reuse)
  - **192K (189,317 tok)**: Prefill `1268.8 → 1657.3 tok/s` (`149.21s → 114.23s`, **-23.4% / -35s TTFT**); T1/T2 decode `63.1/82.9 → 100.4/104.4 tok/s` (`99.95%` prefix reuse), 2-needle NIAH **2/2 PASS**
- **More Memory Headroom**: `192K` minimum `MemAvailable = 1,757.0 MiB` (`1.72 GiB`, `Swap = 0`), **+170.6 MiB** higher than `v0.6.4` (`1,586.4 MiB`), because `DFlash2-Agent` (`int8`) skips loading the built-in MTP weights.
- **Vision & Live Telemetry**: `vision=int8` 5/5 visual QA PASS (`114.62 tok/s`, `ttft=0.484s`); `/v1/stats` `active_job` real-time fields verified PASS.

---

## 2. Full 8-Group A/B Matrix

| Group | Engine & Key Flags | Cold 4-task Wtd/Mean (tok/s) | Warm 4-task Wtd/Mean (tok/s) | 64K T1 Prefill / Dec | 64K T2 Reuse / Dec | 192K T1 Prefill / Dec | 192K T2 Reuse / Dec | NIAH (64K/192K) | Min MemAvail | Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (Baseline)** | `v0.6.4`, MTP, buffered `mmap` | 58.48 / 61.34 | 75.33 / 78.81 | 1409.3 / 65.2 | 99.86% / 68.5 | 1268.8 / 63.1 | 99.95% / 82.9 | 2/2 \| 2/2 | 1586.4 MiB | 0 |
| **B1** | `v0.7.0`, MTP, `--ple-io mmap` (d=7) | 55.26* / 58.30* | 78.66* / 83.98* | 1789.1* / 58.5* | 0%* / 68.3 | 1640.7* / 58.8* | 0%* / 76.4 | 1/2* \| 1/2* | 1709.4 MiB | **4** (`bump`) |
| **B2** | `v0.7.0`, MTP, `direct auto` (1059M, d=7) | 65.09* / 69.24* | 72.61* / 77.34* | 1754.9 / 69.8 | 99.86% / 82.7 | 1641.9* / 72.2* | 0%* / 77.3 | 2/2 \| 1/2* | **1482.0 MiB** | **3** (`bump`) |
| **B3c** | `v0.7.0`, MTP, `direct off` (d=6) | 68.35 / 71.48 | 68.74 / 71.73 | — | — | — | — | — | 2814.5 MiB (std4) | 0 |
| **B3b** | `v0.7.0`, MTP, `direct 768mb` (d=6) | 70.71 / 74.41 | 78.06 / 81.94 | 1755.5 / 74.4 | 99.86% / 88.9 | 1639.3 / 86.2 | 99.95% / 86.4 | 2/2 \| 2/2 | **1496.1 MiB** | 0 |
| **B3a (Best MTP)** | `v0.7.0`, MTP, `direct 512mb` (d=6) | **70.70 / 74.41** | **77.94 / 81.85** | **1755.8 / 79.0** | **99.86% / 80.3** | **1640.3 / 73.0** | **99.95% / 83.3** | **2/2 \| 2/2** | **1630.4 MiB** | 0 |
| **C2** | `v0.7.0`, `DFlash2-Agent`, `512mb` (d=7) | 78.61 / 90.25 | 86.33 / 98.11 | — | — | 1648.5 / 89.2 | 99.95% / 108.9 | — \| 2/2 | 1874.3 MiB | 0 |
| **C1 (Recommended)** | **`v0.7.0`, `DFlash2-Agent`, `512mb` (d=6)** | **81.55 / 92.01** | **91.38 / 102.84** | **1775.8 / 100.8** | **99.86% / 117.8** | **1657.3 / 100.4** | **99.95% / 104.4** | **2/2 \| 2/2** | **1757.0 MiB** | 0 |

*\* B1/B2 on tag `ea2a4aa6` hit `bump: overflow (need 51806208 bytes, limit 51585024)` under MTP `d=7`; fixed upstream in `b859656d` (PR #232) and also avoided by `--draft-tokens 6`.*

---

## 3. Per-Task Warm Decode Breakdown (`tok/s | spec_tokens_per_round`)

| Group | Chinese Analysis (Q1) | Python Code (Q2) | Agent JSON (Q3) | Math Reasoning (Q4) |
| :--- | :---: | :---: | :---: | :---: |
| **A (`v0.6.4` MTP)** | 54.96 \| 2.069 | 100.61 \| 3.842 | 81.69 \| 4.024 | 77.97 \| 3.430 |
| **B3a (`v0.7.0` MTP 512M d=6)** | 57.34 \| 2.129 | 105.12 \| 3.813 | 90.20 \| 3.961 | 74.73 \| 3.116 |
| **C1 (`v0.7.0` DFlash2 512M d=6)** | **57.55** \| 1.936 | **133.24** \| 4.294 | **133.52** \| 4.562 | **87.05** \| 2.971 |

- **Thinking mode spot-check (C1, `reasoning_effort="medium"`, Agent JSON)**: `91.61 tok/s`, `spec=3.214`, 0 errors.

---

## 4. Key Tuning Takeaways for 32 GB Unified Memory Orin

1. **`--ple-cache 512mb` is the sweet spot for 256K context**:
   - `512 MiB` (`7,064,090` slots) matches `768 MiB` and `auto (1059 MiB)` within `<0.2%` decode speed, while keeping `192K` `MemAvailable` safely above `1.63–1.76 GiB` (`1059 MiB` / `768 MiB` dipped below `1.5 GiB` under `192K` stress).
2. **`--draft-tokens 6` beats `d=7` on 16-SM Orin**:
   - Even with `DFlash2-Agent` (zero overflow at `d=7`), `d=6` is `4.8%–12.6%` faster overall on Orin's 16 SMs because verifying 1 fewer token reduces MoE expert memory traffic.
3. **Why `DFlash2-Agent` beats built-in MTP even when `spec` is slightly lower**:
   - DFlash2 drafts all 6 tokens in 1 parallel forward pass vs MTP's 6 sequential passes, cutting draft latency and naturally batching PLE `io_uring` reads.
4. **Live `/v1/stats` `active_job` patch preserved**:
   - Kept `scheduler.{h,cpp}` and `openai.cpp` telemetry hooks so monitoring panels continue receiving real-time `phase`, `decode_tok_s`, and `kv.used_tokens`.

---

## 5. High-PLE `Q4_K_S` Comparison (`Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q4_K_S`, `13.11 GiB Q5_0 PLE`)

Measured on the same NVIDIA DRIVE Orin P3663 hardware profile (`28.73 GiB`, `Swap = 0`, `256K kv=seal4`, `temperature=0`, Cold pre-run `sync && echo 3 > /proc/sys/vm/drop_caches`) for a monolithic `Q4_K_S` checkpoint carrying a larger `13.11 GiB Q5_0` disk PLE:

| Scenario | `v0.6.4` Baseline<br>(`buffered PLE`, `vision=int8`, `tau=0.65`) | `v0.7.0` Default<br>(`direct + 921M`, `vision=int4`, `tau=0.65`) | `v0.7.0` Production<br>(`direct + 256M`, `vision=int4`, `tau=0.75`, `sched=none`) | Gain vs `v0.6.4` |
|---|---:|---:|---:|---:|
| Chinese Cold (`ZH_COLD`) | `50.73 tok/s` | `60.81 tok/s` | **`66.91 tok/s`** | **`+31.9%`** |
| Chinese Warm (`ZH_WARM`) | `59.66 tok/s` | `67.45 tok/s` | **`74.61 tok/s`** | **`+25.1%`** |
| Code Warm (`CODE_WARM`) | `76.03 tok/s` | **`93.22 tok/s`** | `87.49 tok/s` | **`+15.1%`** |
| 4K Prefill (`PREFILL_4K`) | `1,449.9 tok/s` | `2,033.9 tok/s` | `2,037.8 tok/s` *(1024M run)* | **`+40.5%`** |
| **192K Long Context (`190,422 tok`)** | — | — | **`1,711.9 tok/s` pref / `61.82 tok/s` dec** | **`min_MemAvail = 1,898 MiB`** |
| Post-short `MemAvailable` | `1,715 MiB` | `2,054 MiB` | **`2,655 MiB`** | Zero page-cache thrash |

**Takeaway for `13.11 GiB` PLE + `MTP`:** Setting `--ple-cache 256M` (`2,917,776` slots) with `MALLOC_MMAP_THRESHOLD_=131072` prevents lazy `RamCache` fault growth from crowding out unified RAM at `192K` context (keeping `min_MemAvail = 1,898 MiB`), while `--min-confidence 0.75` and `--draft-tokens 6` trade `-6.1%` code speed for `+10.6%` faster Chinese decode (`67.45 → 74.61 tok/s`) on Orin's 16 SMs.

---

## 6. Post-Merge Verification Matrix on `5a16f30e` (PR #232 + Runtime Tuning, T1–T5)

After merging upstream `5a16f30e` (PR #232) with our `/v1/stats` live `active_job` patch, five targeted verification suites were run on the same DRIVE Orin P3663 (`UD-IQ4_XS`, `256K kv=seal4`, `temperature=0, seed=42`, Cold = `drop_caches=3`):

| Test | Configuration | Key Result | Memory / Stability |
| :--- | :--- | :--- | :--- |
| **T1 (PR #232 gate)** | MTP default `d=7`, `direct 512mb` | Cold `68.59` / Warm `75.58 tok/s` (`~3%` slower than `d=6`) | **`0` `bump: overflow`**, `0 vmm_fallback`, NIAH `2/2`, live `/v1/stats` `active_job` verified |
| **T2a/T2b (MTP `tau`)** | MTP `d=6`, `256mb` + `MALLOC_ARENA_MAX=2` + `MALLOC_MMAP_THRESHOLD_=131072` | `tau=0.75` best: Cold **`73.11 / 76.70`**, Warm **`80.16 / 83.85`** (beats `0.70` `71.97 / 79.11` and default `0.80` `70.70 / 77.94`) | 192K `min_MemAvail = 1,951.2 MiB`, `0` errors |
| **T3a/T3b/T3c (`DFlash2-Agent`)** | `DFlash2-Agent d=6` + `MALLOC_*` (`256mb` vs `512mb`, `tau=0.80` vs `0.75`) | `512mb` Warm **`91.40 / 102.87`** (vs `256mb` `91.03 / 102.41`), 192K T2 **`115.19 tok/s`**; `tau=0.75` has **zero effect** on parallel-block DFlash2 (`91.37` vs `91.40`, identical `spec`) | `512mb` + `MALLOC_*`: single-192K **`min_MemAvail = 1,973.4 MiB`** (`64K+192K` back-to-back `256mb` `1,771.8 MiB` vs `512mb` `1,757.0 MiB`); block `scheduler=none` `<0.3%` diff |
| **T4 (`vision=int4` vs `int8`)** | Fresh-start A/B on `mmproj-BF16.gguf` | `vision_test.png` **5/5** with character-for-character identical Chinese/English/digit OCR; hot decode `137.51` vs `128.94 tok/s` | **`+145.0 MiB` `MemAvailable`** (`-189.3 MiB` VRAM: `24,608.9` vs `24,798.2 MiB`) |
| **T5 (Thinking guardrails)** | `--thinking-answer-reserve 512 --thinking-loop-guard on` (`reasoning_effort=high`, `max_tokens=768`) | Baseline `reserve=0` spent `768/768` in thinking → `0` content chars; `reserve=512` auto-closed `</think>` at `523` tokens and produced complete structured Markdown (`96.11 tok/s`) | `0` errors |

---

## 7. `LiberShift-MACaQ-R-Q4_K_S` (`13.11 GiB PLE`) A/B: Built-in `MTP` vs `DFlash2-Agent`

Tested on DRIVE Orin P3663 (`28.73 GiB`, `256K kv=seal4, vision=int4`, `--ple-io direct --draft-tokens 6`, `temperature=0, seed=42`) using the synced `5a16f30e` + `/v1/stats` build (`DFlash2-Agent`: `dari-ai/Qwen4-35B-A3B-DFlash2-Agent`, `heap=358.8 MiB`, `codebooks=123.1 MiB int8`):

| Mode & Task | `MTP` (`256M, tau=0.75`) | **`DFlash2-Agent` (`256M`)** | `DFlash2-Agent` (`512M`) | `DF2 256M` vs `MTP` |
|---|---:|---:|---:|---:|
| Idle VRAM / `MemAvailable` | `24.48 GiB` / `4,500 MiB` | **`24.26 GiB` / `4,554 MiB`** | `24.26 GiB` / `4,553 MiB` | `-220 MiB` VRAM |
| Thinking `ZH_COLD` (256) | **`67.07 tok/s`** (`tpr=2.22`) | `64.65 tok/s` (`tpr=1.78`) | `64.68 tok/s` (`tpr=1.78`) | `-3.6%` |
| Thinking `ZH_WARM` (256) | **`74.49 tok/s`** (`tpr=2.09`) | `72.75 tok/s` (`tpr=1.78`) | `72.92 tok/s` (`tpr=1.78`) | `-2.3%` |
| Thinking `CODE_WARM` (256) | **`87.41 tok/s`** (`tpr=2.52`) | `83.37 tok/s` (`tpr=2.24`) | `83.48 tok/s` (`tpr=2.24`) | `-4.6%` |
| Thinking `AGENT_JSON` (384) | `90.23 tok/s` (`tpr=2.68`) | `93.14 tok/s` (`tpr=2.62`) | **`93.23 tok/s`** (`tpr=2.62`) | **`+3.2%`** |
| Thinking `MATH_WARM` (384) | `119.90 tok/s` (`tpr=3.87`) | `150.96 tok/s` (`tpr=4.45`) | **`151.05 tok/s`** (`tpr=4.45`) | **`+25.9%`** |
| `PREFILL_4K` (pref / dec) | `2,038.8` / `56.57 tok/s` | **`2,052.4` / `61.07 tok/s`** | `2,054.8` / `59.42 tok/s` | **`+8.0%` dec** |
| `VISION_QA` (64x64 test) | **`108.93 tok/s`** (`0.164s`, PASS) | `100.06 tok/s` (`0.165s`, PASS) | `100.17 tok/s` (`0.166s`, PASS) | `-8.1%` |
| **`CTX_192K` (`190,422 tok`)** | `1,711.9` / `61.82 tok/s`<br>*(`minMem 1,898 MiB`)* | **`1,722.9` / `77.24 tok/s`**<br>*(`minMem 1,725 MiB`)* | `1,726.4` / `73.07 tok/s`<br>*(`minMem 1,689 MiB`)* | **`+24.9%` dec** |
| Non-Thinking `ZH_NT` (256) | `71.65 tok/s` (`acc=1.71`) | **`86.80 tok/s`** (`acc=2.00`) | — (`c=0`: `72.72`) | **`+21.1%`** |
| Non-Thinking `CODE_NT` (256) | `99.86 tok/s` (`acc=2.11`) | `106.30 tok/s` (`acc=2.07`) | — (`c=0`: **`111.36`**) | **`+6.4%`** |
| Non-Thinking `MATH_NT` (384) | `109.41 tok/s` (`acc=2.87`) | **`120.82 tok/s`** (`acc=2.72`) | — (`c=0`: `111.73`) | **`+10.4%`** |

**Takeaway:** On high-PLE fine-tuned checkpoints (`13.11 GiB Q5_0`), `--ple-cache 256M` outperforms `512M` at `192K` (`77.24 vs 73.07 tok/s`, `min_MemAvail 1,725 vs 1,689 MiB`), and `DFlash2-Agent` delivers `+10% ~ +26%` speedups on non-thinking dialogue, math, and `192K` long context with lower idle VRAM.

---

## 8. `v0.7.0-orin2`: `UD-IQ4_XS` (`10.73 GiB PLE`) Direct-PLE Tree Verify + `wide=127` + AIMD Window Preservation

Tested on DRIVE Orin P3663 (`28.73 GiB`, `256K kv=seal4, vision=int4`, `--ple-io direct --ple-cache 512mb`, `DFlash2-Agent`, `MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072`, `temperature=0, seed=42`):

| Mode & Task | `D6_DECOUPLED` (`-d 6`, `512M`) | `TREE_AUTO` (`512M`, PR #2) | `TREE_AUTO` (`512M`, +P0-2/P1-1) | `TREE_AUTO` (`256M`, PR #2) |
|---|---:|---:|---:|---:|
| `std4:warm` Weighted / Mean (`tok/s`) | **`88.01 / 97.19`** (`spec 3.38`) | `82.80 / 95.16` (`spec 3.81`) | `82.74 / 95.08` (`spec 3.81`) | `82.21 / 94.51` (`spec 3.81`) |
| Warm Q1 Chinese / Q2 Python / Q3 JSON / Q4 Math | **`57.52`** / `125.98` / **`122.11`** / `83.13` | `48.89` / **`127.96`** / `118.08` / `85.72` | `48.85` / `127.69` / `118.02` / **`85.76`** | `48.54 / 126.90 / 117.63 / 84.97` |
| Non-Thinking Chinese (`ZH_NT`, 256) | **`60.85 tok/s`** (`spec 2.20`) | `51.44 tok/s` (`spec 2.48`) | `51.29 tok/s` (`spec 2.48`) | — |
| Code Edit (`COPY_EDIT`, 1,176 tok) | **`350.59–351.20 tok/s`** (`spec 55.95`) | **`353.77 tok/s`** (`spec 51.09`) | `344.47 tok/s` (`spec 53.41`, `22` rounds) | — |
| Verbatim Code (`VERBATIM_CODE`, 693 tok) | `362.21–362.78 tok/s` (`spec 57.67`) | `375.63 tok/s` (`spec 53.23`, `13` rounds) | **`383.41–384.69 tok/s`** (`spec 57.67`, `12` rounds) | — |
| `64K` Prefill / T1 / T2 (`tok/s`, NIAH) | — | **`1,803.3 / 90.16 / 119.91`** (`2/2`) | — | — |
| `192K` Prefill / T1 / T2 (`tok/s`, NIAH) | — | **`1,657.1 / 82.31 / 127.49`** (`2/2`) | — | `1,645.6 / 70.19 / 117.65` (`2/2`) |
| Lowest `MemAvailable` (`Swap = 0`) | `2,881.3 MiB` *(short suites)* | **`2,535.5 MiB`** *(incl. 64K+192K+vis)* | `3,104.5 MiB` *(short suites)* | **`2,723.0 MiB`** *(incl. std4+192K)* |
| Vision (`vision=int4`, `vision_test.png`) | — | **5/5 PASS** (`109.07 tok/s`) | — | — |

**Key findings & engineering fixes in `v0.7.0-orin2`:**
1. **Why pure tree mode saves `~780 MiB` at `64K+192K`**: Pure tree verify captures only a single `m=8` CUDA Graph (`min_MemAvail = 2,535.5 MiB`, `maxVRAM = 26,871.6 MiB`), whereas dynamically toggling tree vs linear (`m=1..8`) captures both graph families and spikes `192K maxVRAM` to `27,833.2 MiB` (`min_MemAvail = 1,727.8 MiB`) while hurting latency. Therefore online tree/linear switching was tested and intentionally **excluded**.
2. **P0-2 boundary & parity fixes**: Unified `k_wide_min_draft_tokens = 15` across `SuffixHybridMixin` and `WideVerifyPolicy` (fixing `--draft-tokens 8..14` silently disabling wide suffix bursts); extracted shared `__host__ __device__` `ple_hash.h` enforcing `p >= 0 && p < node` on both CPU and GPU (`tests/orin/ple_hash_test.cu` verified `0 failures` on Orin `sm_87`).
3. **P1-1 AIMD window preservation**: Replacing the hard `tree_wide_win_ = 8` reset in `HybridDFlash2` with `std::max(8, tree_wide_win_ / 2)` recovered `VERBATIM_CODE` tree `tpr` from `53.23` (`375.63 tok/s`) to **`57.67` (`383.41–384.69 tok/s`)**.
4. **Deployment trade-off on `UD-IQ4_XS`**: Keep `--draft-tokens 6 --ple-cache 512mb` for balanced daily Chinese + coding/editing (`57.5–60.8 tok/s` Chinese + `351–363 tok/s` wide bursts); omit `--draft-tokens` (`TREE_AUTO`, `512mb`) when prioritizing `192K` multi-turn speed (`127.49 tok/s`), verbatim reuse (`384 tok/s`), and maximum `192K` memory headroom (`2,535 MiB`).

---

## 9. `qwen4_seg`: Qwen4 248K Segmented `compact_q4` Shortlist (`LiberShift Q4_K_S`, `91ff267`)

Reorganized non-EXL3 Qwen4 draft shortlists from contiguous prefixes (`65,536 / 98,304 / 151,552`) to 16-row aligned nested segments (`66,560 / 92,192 / 119,200 / 248,320`), packing `[0, 65536)` + `[247808, 248320)` + `[95712, 121344)` + `[121344, 148352)` (`118,688` rows, `106.8 MiB`) into `compact_q4_buf_` via row-mapped `repack_q6k_to_q4_tiles` so Chinese never falls back onto `151K` `Q6_K`:

| Mode & Task (`LiberShift Q4_K_S`, `256M`, `temp=0, seed=42`) | `PLAIN` (`none`) | `LEGACY_D6` (`prefix`, `-d 6`) | `SEG_D6` (`qwen4_seg`, `-d 6`) | `LEGACY_TREE` (`prefix`, `TREE`) | **`SEG_TREE` (`91ff267`, `TREE`)** |
|---|---:|---:|---:|---:|---:|
| Non-Thinking `ZH_NT` (256) | `57.77 t/s` | `82.72 t/s` | **`91.28–91.70 t/s`** | `75.55 t/s` | **`90.43–90.62 t/s`** (`tpr 3.19`) |
| Thinking `ZH_THINK` (512) | `57.05 t/s` | `67.51 t/s` | `71.28–71.48 t/s` | `65.63 t/s` | **`75.64–75.72 t/s`** (`tpr 2.61`) |
| Non-Thinking `CODE_NT` (256) | `58.66 t/s` | `104.87 t/s` | `104.87 t/s` | `106.30 t/s` | **`106.45 t/s`** (`tpr 3.81`) |
| Non-Thinking `MATH_NT` (256) | `59.29 t/s` | `137.59 t/s` | `137.30 t/s` | `161.03 t/s` | **`160.72 t/s`** (`tpr 5.76`) |
| Code Edit `COPY_EDIT` (300) | — | `188.10 t/s` | `188.08 t/s` | — | **`232.10 t/s`** (`tpr 15.74`) |
| Verbatim Code `VERBATIM_CODE` (291) | — | **`402.70 t/s`** | `402.16 t/s` | — | `395.49 t/s` (`tpr 36.38`) |
| `64K` Prefill / Dec (`64,023 tok`) | — | — | — | — | **`1,904.5 / 89.07 t/s`** (`MemAvail 2,585.8 MiB`) |
| `210K` NIAH (`210,047 tok`) | — | — | — | — | **`1,730.2 / 60.54 t/s`** (`MemAvail 2,071.5 MiB`, PASS) |
| Idle / End `MemAvailable` | `3,643.7 MiB` | `2,548.3 MiB` | `2,603.0 MiB` | `2,907.5 MiB` | **`2,935.5 MiB`** |

**Verified trade-off checks:**
1. **`draft=int4` vs `int8` (`91ff267` `TREE`)**: `draft=int4` saved `0.3 ms/round` (`35.2 -> 34.9 ms`) and `148 MiB` heap+codebooks, but dropped `ZH_THINK` (`75.72 -> 66.75 tok/s`) and `MATH_NT` (`160.72 -> 153.98 tok/s`); default `draft=int8` remains strictly better overall.
2. **`--ple-cache 512M` vs `256M` (`91ff267` `TREE`)**: `512M` showed no speed advantage on `LiberShift` (`ZH_NT 90.26 vs 90.62`, `ZH_THINK 75.46 vs 75.64`) while costing `256 MiB` RAM, so `256M` remains optimal.
3. **Dual-graph runtime Tree<->Walk switching (`b7486f7`)**: Verified slower than single-graph `SEG_TREE` on `ZH_NT` (`83.50 vs 90.62`), `ZH_THINK` (`70.55 vs 75.72`), and `CODE_NT` (`105.58 vs 106.45`) while reducing `MemAvailable` by `~440–495 MiB`, confirming `13ea05e` single-graph pure `TREE_AUTO` as the best default.

---

## 10. `v0.7.0-orin3`: Layer-0 PLE Overlap, 6-Tier `qwen4_seg v2`, & Orin Bellman Calibration (`Heretic UD-IQ4_XS` + `UD-Q8_K_XL PLE`)

Tested on live DRIVE Orin (`28.73 GiB`, `Swap = 0`, `Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS` + `20.27 GiB UD-Q8_K_XL PLE` + `--ple-io direct --ple-cache 2048M --quant kv=seal4,vision=int4 --ctx 262144`, `DFlash2-Agent`):

### 10A. Empirical Orin MoE Latency Curve (`T(m)` via `--drafter none` vs `--draft-tokens 1/3/5/6`)

- Pure single-step decode (`m=1`, `--drafter none`): **`18.64–19.34 ms/tok`** (`51.2–53.4 tok/s`).
- Minimal spec verify (`m=2`, `--draft-tokens 1`): **`26.55–27.96 ms/rnd`** (`c0_ratio = T(m=1)/T(m=2) ≈ 0.70` vs hardcoded `0.80`).
- Marginal verify cost (`m=4 / 6 / 7`): **`29.48–31.19 ms` / `30.62–34.28 ms` / `30.32–37.49 ms`** (~`1.5–2.0 ms/tok` -> `step_cost_ratio ≈ 0.068` vs hardcoded `0.095`).
- `draft=int4` (`DF2_DT6_INT4`) vs `draft=int8` (`DF2_DT6`): saved `60 MiB` codebook VRAM and lifted `CODE_NT` (`93.1 → 95.1 tok/s`), but lowered `ZH_NT` (`65.2 → 61.9`) and `ZH_THINK` (`84.9 → 81.6`); `draft=int8` kept as default.

### 10B. Isolated Optimization 1+2+3 Attribution (`tok/s` | `ms/rnd` | `accept/rnd`)

| Task (`temp=0` unless noted) | Orig Baseline (`tree` 7, `09:16`) | `0+0` (`-d 6`, `09:30`) | `+Opt2` (`qwen4_seg v2`, `09:31`) | `+Opt1+2` (`-d 6`, `09:32`) | **`Opt1+2+3` Default (`2b5a7ad`, `cost=0.068/0.70, tree=off`)** |
|---|---:|---:|---:|---:|---:|
| `ZH_NT` (256) | `61.2` (`38.2ms`, 1.34) | `54.7` (`35.89ms`, 0.96) | `65.9` (`30.24ms`, 0.99) | **`67.3`** (`29.60ms`, 0.99) | `64.6` (`30.35ms`, 0.96) *(0.095/0.80: `67.9`)* |
| `ZH_THINK` (512) | `80.7` (`37.5ms`, 2.03) | `75.7` (`33.25ms`, 1.52) | `82.4` (`30.70ms`, 1.53) | `83.8` (`30.19ms`, 1.53) | **`89.5`** (`31.72ms`, 1.84) |
| `CODE_NT` (256) | `89.9` (`38.9ms`, 2.51) | `94.4` (`31.40ms`, 1.97) | `95.0` (`31.20ms`, 1.97) | `97.2` (`30.49ms`, 1.97) | **`107.9`** (`31.92ms`, 2.45) |
| `MATH_NT` (256) | `153.8` (`37.7ms`, 4.89) | `133.1` (`37.56ms`, 4.00) | `131.7` (`37.24ms`, 3.90) | `134.5` (`36.47ms`, 3.90) | **`152.8`** (`36.27ms`, 4.54; `T=0.6`: **`163.3`**) |
| `ZH_AGENT` (JSON, stop) | `41.6` (`41.0ms`, 0.74) | `50.2` (`34.30ms`, 0.72) | `53.6` (`28.16ms`, 0.52) | **`54.7`** (`27.59ms`, 0.52) | `51.5` (`27.30ms`, 0.41; `c0=0.65`: `54.6`) |
| `COPY_EDIT` (192) | `184.5` | `167.5` (`82.41ms`) | `167.1` (`82.60ms`) | `168.4` (`81.97ms`) | **`185.2`** (`74.50ms`, 13.20) |
| `64K` / `199K` NIAH | — | — | — | — | **`66,407 tok`**: `1,766.7 tok/s` pref, PASS, `MemAvail 3,191 MiB`<br>**`199,203 tok`**: `1,737.5 tok/s` pref, PASS, **`MemAvail 2,750 MiB`**, 0 errors |
