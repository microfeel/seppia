# seppia-orin-sm87: Seppia v0.7.0 Port for NVIDIA Orin (`aarch64 / sm_87 / CUDA 12.2 / Unified Memory`)

将上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia)（`v0.7.0` @ [`5a16f30`](https://github.com/sfumato-ai/seppia/commit/5a16f30ea1283d79c73bee2e6a9912b8678172a8)，含 PR #232 MTP scratch 溢出修复）移植并实机调优至 **NVIDIA Orin (`Tegra234 / sm_87`，16 SMs，32 GB 统一内存 `28.73 GiB`，Ubuntu 20.04 `glibc 2.31`，驱动 CUDA 12.1 + 运行时 CUDA 12.2)**。

当前最新版本为 [**`v0.7.0-orin3`**](https://github.com/laoguodong/seppia-orin-sm87/releases/tag/v0.7.0-orin3)，在 **推荐生产配置（`Heretic UD-IQ4_XS` + `20.27 GiB UD-Q8_K_XL` PLE + `DFlash2-Agent` + `--ple-io direct --ple-cache 2048M --quant kv=seal4,vision=int4 --ctx 262144`）** 下实测：
- **高频生成吞吐**：思考中文 **`89.5 tok/s`**、代码生成 **`107.9 tok/s`**、数学推导 **`152.8 tok/s`**（`temp=0.6` 可达 **`163.3 tok/s`**）、代码改写 **`185.2 tok/s`**、长生成实机对话 **`127.7 tok/s`**；
- **256K 统一内存长上下文（`Swap = 0`）**：`64K`（`66,407 tok`）Prefill **`1,766.7 tok/s`**、`199K`（`199,203 tok`）Prefill **`1,737.5 tok/s`**，NIAH 均通过（最低可用内存 **`2,750 MiB`**）。

> 历史版本（`v0.6.4`、`v0.7.0`、`v0.7.0-orin2`、`LiberShift Q4_K_S`、内置 `MTP` 及各消融实验数据）已归档至 [`docs/BENCH_V070.md`](docs/BENCH_V070.md)，本 README 仅保留最新推荐配置实测成绩。

---

## 两条投机采样技术路线：内置 `MTP` vs 外置 `DFlash2`

Seppia 引擎内这两种主神经草稿器为**互斥二选一**（默认开启 `--drafter dflash2` 时会自动叠加历史前缀 n-gram 精确匹配，形成 `DFlash2 + Suffix` 混合草稿；无法同时开启 `DFlash2 + MTP`）：

| 对比维度 | 路线 1：内置 **`MTP`** (`--drafter mtp`) | 路线 2（推荐）：外置 **`DFlash2-Agent`** (`--drafter dflash2`) |
|---|---|---|
| **模型来源与体积** | 无需额外下载，直接读取主 GGUF 自带的 MTP 头权重 | 需单独下载 **`~754 MiB`** BF16 Safetensors（加载时自动量化 `int8`，`heap = 359.6 MiB`，`codebooks = 123.1 MiB`） |
| **草稿生成原理** | 单层自回归头串行预测 `1..6` 步，消费主模型末层隐状态 | **5 层轻量 GQA 单次前向并行起草**，抽取主模型 `[19, 23, 27, 31, 35]` 层隐藏态 + Suffix 精确前缀匹配（`wide=127`） |
| **I/O 与并行度** | 串行逐 token 起草，频繁触发单步校验 | 单次并行起草，自然批量化 NVMe `O_DIRECT` PLE 读取，草稿延迟大幅下降 |
| **显存 / 统一内存行为** | 需加载 GGUF 内置 MTP 权重与对应 KV | 自动跳过内置 MTP；`v0.7.0-orin3` 默认 `tree=off`（线性自适应 Bellman `max_tokens=7`），兼顾低延迟与长上下文内存冗余 |
| **推荐运行参数** | `--drafter mtp --draft-tokens 6 --min-confidence 0.75` | 默认不传 `--draft-tokens`（`cost=0.068/0.70, tree=off, wide=127`）；需要启用 8 节点树验证可设 `SEPPIA_DFLASH2_TREE=1`；短/低置信中文可叠加 `--draft-tokens 6` |

### `DFlash2` 草稿器下载地址

- **强烈推荐 — Agent / 代码 / 数学 / 中文综合优化微调版（`~754 MiB` BF16 Safetensors）**：
  - Hugging Face：[`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent)
  - 模型直链：[`model.safetensors`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/resolve/main/model.safetensors) · [`config.json`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/resolve/main/config.json)
  ```bash
  hf download dari-ai/Qwen4-35B-A3B-DFlash2-Agent --local-dir /path/to/Qwen4-35B-A3B-DFlash2-Agent
  ```
- **原版基础草稿器参考（`~754 MiB`）**：
  - Hugging Face：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
  ```bash
  hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /path/to/Qwen4-35B-A3B-Dflash2
  ```

> 注：如果环境使用国内镜像，可将 `huggingface.co` 替换为镜像站点或设置 `HF_ENDPOINT=https://hf-mirror.com`。

---

## Orin 最新推荐配置实测（`v0.7.0-orin3`）

- **测试平台**：NVIDIA DRIVE Orin (`aarch64` / `sm_87`, 16 SMs, `28.73 GiB` 统一内存, `Swap = 0`)
- **软件版本**：[`v0.7.0-orin3`](https://github.com/laoguodong/seppia-orin-sm87/releases/tag/v0.7.0-orin3)（`5a16f30e` + 优化 `1+2+3`，[CI Run 49950675377](https://github.com/laoguodong/seppia-orin-sm87/actions/runs/49950675377)）
- **推荐配置**：`Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS` + `UD-Q8_K_XL` 外部 PLE（`20.27 GiB`）+ `DFlash2-Agent` + `--ple-io direct --ple-cache 2048M --quant kv=seal4,vision=int4 --ctx 262144 --thinking-answer-reserve 512 --thinking-loop-guard on`（默认自适应 Bellman：`cost=0.068/0.70`, `tree=off`, `max_tokens=7`, `wide=127`）

| 测试场景 | 解码 / 预填充吞吐 | 关键指标 / 内存水位 | 备注 |
|---|---:|---|---|
| **非思考中文 (`ZH_NT`, 256 tok)** | **`64.6 tok/s`** | `30.35 ms/rnd`, `accept=0.96/rnd` | `temp=0`；侧重短中文可加 `--draft-tokens 6`（`67.3 tok/s`） |
| **思考中文 (`ZH_THINK`, 512 tok)** | **`89.5 tok/s`** | `31.72 ms/rnd`, `accept=1.84/rnd` | `temp=0` |
| **代码生成 (`CODE_NT`, 256 tok)** | **`107.9 tok/s`** | `31.92 ms/rnd`, `accept=2.45/rnd` | `temp=0` |
| **数学推导 (`MATH_NT`, 256 tok)** | **`152.8 tok/s`**<br>*(`T=0.6`: **`163.3 tok/s`**)* | `36.27 ms/rnd`, `accept=4.54/rnd` | 覆盖 `temp=0` 与 `temp=0.6` 采样场景 |
| **Agent JSON (`ZH_AGENT`, stop)** | **`51.5 tok/s`** | `27.30 ms/rnd`, `accept=0.41/rnd` | `temp=0`；`-d 6` 可达 `54.7 tok/s` |
| **代码改写 (`COPY_EDIT`, 192 tok)** | **`185.2 tok/s`** | `74.50 ms/rnd`, `accept=13.20/rnd` | `wide=127` 后缀突发加速 |
| **实机长对话 (`prompt=59, gen=1999`)** | **`127.7 tok/s`** | `decode=15.649 s`, `accept=4.31/rnd` | 生产服务真实日志，`vram=26.60/28.73 GiB` |
| **`64K` NIAH 长上下文 (`66,407 tok`)** | Prefill **`1,766.7 tok/s`**<br>Decode `41.8 tok/s` | **PASS**（`ORIN-SM87-94827`）<br>`vram=25.61 GiB`, `MemAvail=3,191 MiB` | `Swap = 0`，`accept=1.33/rnd` |
| **`199K` NIAH 长上下文 (`199,203 tok`)** | Prefill **`1,737.5 tok/s`**<br>Decode `57.3 tok/s` | **PASS**（`DRIVE-OPT3-73195`）<br>`vram=26.04 GiB`, **`MemAvail=2,750 MiB`** | `Swap = 0`，`accept=1.60/rnd` |

---

## 移植补丁核心改动（[`patches/seppia-orin-sm87.patch`](patches/seppia-orin-sm87.patch)）

完整架构拆解见 [`docs/PORT_NOTES.md`](docs/PORT_NOTES.md)：

1. **升级至上游 `v0.7.0` (`5a16f30e`) 内核与 PLE 块缓存路径**：
   - `Q4_K` `gate+up` 专家自动重排为 `s8tc_16x256`，解码启用 **`moe_mma=ON`** INT8 Tensor Core；预填充走 `w8a8_gemm` + 3-stage `cp.async` GQA + 并行 GDN 扫描；
   - `load.cpp` 在集成 GPU 默认 `auto` 模式下跳过超大 PLE UVA `try_pin`，平滑回落到 `v0.7.0` 原生 `O_DIRECT`（`DirectUring`）+ 行级 **`--ple-cache`** `RamCache`，根除 `4 KB` OS 页缓存颠簸。
2. **统一内存（`cudaDevAttrIntegrated == 1`）零 OOM 适配 + `/v1/stats` 实时状态**：
   - 保留 `probe_vmm()` 非 VMM `cudaMalloc` 回退、`free_vram_bytes()` 基于 `/proc/meminfo` `MemAvailable`、`plan_moe_residency()` `pin_budget = 0` 与 `tier::make()` `auto` 主机 KV 停车层保护；
   - 在 `scheduler.{h,cpp}` 与 `openai.cpp` 保留 `/v1/stats` `active_job` 实时状态上报。
3. **Ubuntu 20.04 (`glibc 2.31`) / CUDA 12.2 / `g++-12` 兼容与 ARM64 CI**：
   - `std::to_array` → `std::array<T, N>{{...}}`、Ubuntu 20.04 内核头文件 `IORING_OP_READ=22` 编译期兼容（`src/core/os/fs.cpp`）、GCC 12 `<format>` → `spdlog/fmt` 回退；
   - [`.github/workflows/build-orin.yml`](.github/workflows/build-orin.yml) 基于 `ubuntu-24.04-arm` + `nvidia/cuda:12.2.2-devel-ubuntu20.04` 自动编译，执行 **0 PTX、纯 `sm_87` SASS、`GLIBC <= 2.31`、静态 `libstdc++`** 门禁校验，并支持 `workflow_dispatch`（含 `release_tag` 与 `artifact_run_id` 复用发布）。
4. **Orin `direct` PLE 树验证解锁 + `SuffixHybridMixin` 突发长度保持**：
   - 在 `ple.{h,cpp}` / `ple_hash.h` / `forward.cpp` / `qwen4.cpp` / `spec.cpp` 复用 `io_pinned` 缓冲区完成树祖先 n-gram 查表，解锁 `--ple-io direct` 下的 `DFlash2` 8 节点树验证（`selector_tree`）；统一 `k_wide_min_draft_tokens = 15` 解耦 `--draft-tokens (< 15)` 与 `wide_max_tokens_`（保留 `15..127` 后缀长突发），树模式 AIMD 窗口采用减半保持。
5. **优化 1：Layer-0 GPU 与 Direct-PLE 解码重迭（`qwen4/{internal.h,forward.cpp}`）**：
   - `--ple-io direct` 下按 `ple_layer_idx` 将解码 CUDA Graph 拆分为 `pre_ple`（Embedding + Layer `0..ple_layer-1`）与 `post_ple`（Layer `ple_layer..end` + Head），使 GPU 执行 Layer-0 计算与 CPU 侧 `ple_hash` / `RamCache` / `DirectUring` 读取及 H2D 搬运并发重迭（`SEPPIA_PLE_OVERLAP=0` 可关闭对比）。
6. **优化 2：6 档 Qwen4 248K 分段 + 跳段 `compact_q4` 短列表（`dflash2.{h,cpp}` / `dflash2_kernels.cu`）**：
   - 将 `compact_q4_buf_` 按 16 行对齐打包为 `[S0(0..32K+tail512), S1(95712..121344), S2(32K..64K), S3(64K..95712), S4(121344..148352)]` 共 **`148,864` 行 Q4 tiles**，并在 `q4_topk_mma_kernel` 中增加 1-gap tile 跳段扫描；
   - `hot_mask_` 扩为 `uint16_t`，提供 `33,792 / 59,424 / 66,560 / 92,192 / 122,368 / 149,376 / 248,320` 6 档代价递增短列表，彻底消除 `248K Q6_K` 溢出回退（`SEPPIA_DFLASH2_SEGMENTS=0` 可回退）。
7. **优化 3：Orin SM87 稀疏 MoE DFlash2 Bellman 成本模型标定（`dflash2.{h,cpp}`）**：
   - 对 `sm_87` / 低带宽 MoE 设备将 Bellman 参数标定为 **`step_cost=0.068, c0=0.70`**，默认以 `max_tokens=7` 线性自适应截断（`tree=off`，仍保留 `HybridDFlash2 wide=127` 突发），开放 `SEPPIA_DFLASH2_TREE` / `SEPPIA_DFLASH2_STEP_COST` / `SEPPIA_DFLASH2_C0_RATIO` 运行时开关。

---

## 快速运行 / Quick Start

1. 从 [**Releases (`v0.7.0-orin3`)**](https://github.com/laoguodong/seppia-orin-sm87/releases/tag/v0.7.0-orin3) 获取预编译包。下载 `seppia-orin-sm87-linux-aarch64.tar.gz` 与 `seppia-orin-sm87-linux-aarch64.tar.gz.sha256` 后执行 `sha256sum -c seppia-orin-sm87-linux-aarch64.tar.gz.sha256` 校验压缩包；解压后运行 `sha256sum -c SHA256SUMS.txt` 校验二进制。
2. 下载推荐草稿器 [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent)，运行 `seppia doctor` 验证驱动与统一内存后启动服务：

```bash
# 推荐配置（v0.7.0-orin3）：Heretic UD-IQ4_XS + Q8_K_XL PLE + DFlash2-Agent + 2048M PLE RamCache + vision=int4
# 注：默认启用线性自适应 Bellman (cost=0.068/0.70, tree=off) 与 wide=127 突发；
#     若长期多轮满 256K 内存吃紧可调为 --ple-cache 1024M；更重权重（如 Q4_K_S）建议 256M~512M
MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 \
LD_LIBRARY_PATH=/path/to/cuda122/lib64 \
./seppia serve /path/to/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS-00001-of-00002.gguf \
  --ple-path /path/to/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL-00002-of-00002.gguf \
  --vision /path/to/mmproj-BF16.gguf \
  --drafter dflash2 --drafter-path /path/to/Qwen4-35B-A3B-DFlash2-Agent \
  --ple-io direct --ple-cache 2048M \
  --quant kv=seal4,vision=int4 --ctx 262144 \
  --thinking-answer-reserve 512 --thinking-loop-guard on \
  --kv-disk off --kv-host-budget off --no-kv-grow --no-qcache \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b

# 备选路线（免外置草稿模型 — 内置 MTP）：
MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 \
LD_LIBRARY_PATH=/path/to/cuda122/lib64 \
./seppia serve /path/to/Qwen4-35B-A3B-model.gguf \
  --vision /path/to/mmproj.gguf \
  --drafter mtp --draft-tokens 6 --min-confidence 0.75 \
  --ple-io direct --ple-cache 512M \
  --quant kv=seal4,vision=int4 --ctx 262144 \
  --thinking-answer-reserve 512 --thinking-loop-guard on \
  --kv-disk off --kv-host-budget off --no-kv-grow --no-qcache \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b
```

systemd 生产服务模板见 [`deploy/seppia-serve.service`](deploy/seppia-serve.service)。

---

## 模型兼容性与换模型指南 / Model Compatibility & Switching Guide

> **结论：这套优化不是某一个微调文件专属，但绑定于 `seppia` 当前支持的模型架构族。** 在支持范围内换模型**无需修改代码或重新编译二进制**，只调整启动参数与配套权重文件即可。

### 1. 引擎支持的模型边界

- 当前版 `seppia`（基于 `5a16f30e`）仅内置注册了 **`qwen4`**（匹配 `general.architecture` 含 `qwen4`，默认预设为 `Qwen4-35B-A3B`，同时通过 GGUF/config 元数据自动识别同族不同层数或有无 PLE 的变体）和 **`inkling2`** 两个模型架构族。
- **跨架构限制**：若要换成 **Llama、Gemma、Qwen3、DeepSeek** 等其他模型家族，当前二进制无法直接加载（需要引擎侧新增对应架构前端或更换推理引擎）。

### 2. 在 `Qwen4` 家族内换模型需要改什么？

| 换模型场景 | 主模型与视觉权重 | 草稿器 (`--drafter`) | `qwen4_seg` 短列表 | 内存与 API 参数调整 |
|---|---|---|---|---|
| **场景 A：同为 `Qwen4-35B-A3B` 架构**<br>（换量化精度 `UD-IQ4_XS`/`Q4_K_S`/EXL3，或同基座微调版） | 更新 `serve` 主模型与 `--ple-path` 路径；同步替换配套 `--vision <mmproj-*.gguf>`（不用视觉可去掉 `--vision`） | 同基座未大改分布可共用 `Qwen4-35B-A3B-DFlash2-Agent`；若 `accept` 明显下降，改为对应微调草稿器，或切回内置 `--drafter mtp` / `--drafter auto` | **只要 `output.weight` 仍为 `Q6_K` 就无需改动**、自动启用全部 6 档 `qwen4_seg`（显存余量 `< 256 MiB` 自动缩档）；若改用其他非 `Q6_K`/`EXL3` 量化则自动跳过 `compact_q4`；可用 `SEPPIA_DFLASH2_SEGMENTS=0` 关闭 | 按权重与 PLE 体积调整 `--ple-cache`（`Heretic + Q8_K_XL` 可开 `1024M~2048M`，重权重 `Q4_K_S` 用 `256M~512M`）；若 `m=1` 占比变化可用 `SEPPIA_DFLASH2_STEP_COST` / `SEPPIA_DFLASH2_C0_RATIO` 微调 |
| **场景 B：`Qwen4` 家族其他尺寸 / 变体**<br>（不同层数、隐藏维或无 PLE 版本） | 更换新模型主权重与对应 `--vision`（`probe` 读取 GGUF 元数据，无 `ple.layers` 时自动跳过 PLE） | **切勿混用 `35B-A3B` 的 `DFlash2`**（校验 `hidden_size` 且绑定 `[19, 23, 27, 31, 35]` 隐状态层）；改用新模型内置 `--drafter mtp` 或对应尺寸的 `DFlash2` | 仍保留 248K 同款词表则自动复用，词表缩小（`< 248080`）则自动回退 | 非思考模型可移除 `--thinking-answer-reserve 512 --thinking-loop-guard on`；小模型可酌情调低 `nvmap-preflight` 门槛 |

---

## 从源码复现编译 / Build from Source

在 ARM64 宿主机使用 `nvidia/cuda:12.2.2-devel-ubuntu20.04` 容器（含 `g++-12`、CMake >= 3.28、Ninja）：

```bash
git clone https://github.com/sfumato-ai/seppia.git
cd seppia
git checkout 5a16f30ea1283d79c73bee2e6a9912b8678172a8
git apply /path/to/patches/seppia-orin-sm87.patch

CC=gcc-12 CXX=g++-12 CUDAHOSTCXX=g++-12 cmake --preset orin \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.2/bin/nvcc
cmake --build --preset orin --target seppia -j"$(nproc)"
```

---

## 许可证 / License

本项目仅提供针对 NVIDIA Orin (`sm_87`) 的移植补丁、部署配置与 CI 工作流，上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) 采用 **Business Source License 1.1 (`BUSL-1.1`)**（个人非商业、学术研究或总资金/年营收低于 100 万美元的实体可免费用于生产，详见 [`LICENSE`](LICENSE)）。使用本项目补丁及预编译二进制均须遵守上游 `BUSL-1.1` 条款。
