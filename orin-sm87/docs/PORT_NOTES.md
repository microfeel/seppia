# Seppia v0.7.0 → NVIDIA Orin（aarch64 / sm_87 / CUDA 12.2 Toolkit + 12.1 Tegra 驱动）移植说明

- 基线：`sfumato-ai/seppia` @ `5a16f30ea1283d79c73bee2e6a9912b8678172a8`（`v0.7.0+4`，含 PR #232 MTP KV scratch 修复）
- 补丁：[`patches/seppia-orin-sm87.patch`](../patches/seppia-orin-sm87.patch)（`git diff` 格式，共 21 个文件）
- 应用：在基线源码根目录执行 `git apply /path/to/patches/seppia-orin-sm87.patch`

## 0. 核心结论（v0.6.4 → v0.7.0）

1. **为什么升级到 `v0.7.0` (`5a16f30e`)**：
   - 上游在 `sm_80+` 上启用了零额外显存重排的 `s8tc_16x256` INT8 Tensor Core MoE（`moe_mma=ON`）、`w8a8_gemm` 预填充与 3-stage `cp.async` GQA，大幅降低 Orin 16 SM 上的反量化与访存开销；
   - 原生提供 `--ple-io direct --ple-cache <SIZE>`（`PleHostTable::RamCache` + `DirectUring`），用准确行槽位替代 `4 KB` OS 页缓存按需缺页，从根源消除高负载下 `pgmajfault` 抖动，同时支持零重复计账的统一内存安全边界；
   - 基于 `5a16f30e`（而非原始 `v0.7.0` tag `ea2a4aa6`）直接带上了 PR #232（`b859656d`），彻底消除 MTP 默认 `--draft-tokens 7` 触发的 `bump: overflow (need 51806208 bytes, limit 51585024)` 报错。
2. **CUDA 12.2 + `g++-12` + Ubuntu 20.04 (`glibc 2.31`) 增量修复**：
   - `nvcc 12.2` EDG 前端对 `std::to_array` 的常量求值限制继续沿用 `std::array<T, N>{{...}}` 修复，并补充覆盖 `v0.7.0` 新增的 `PleIoPreference` / `Exl3DenseMode` 映射表（`include/seppia/{weights,kv,draft,gpu,edit,engine}.h`、`src/models/common/model.h`）；
   - `src/core/os/fs.cpp`：Ubuntu 20.04 5.4 内核头文件缺少 `IORING_OP_READ`（Linux 5.6+ 枚举 `22`），增加 `#ifndef IORING_OP_READ` 回退，确保 `DirectUring` 在 Tegra 5.15 运行时内核正常编译与工作；
   - `src/core/perf.cpp`、`src/cli/doctor.h`、`CMakeLists.txt`：GCC 12 libstdc++ 尚未实现 `<format>`，增加 `__has_include(<format>)` 检测并回退至仓库已内置的 `<spdlog/fmt/fmt.h>`。
3. **保留所有 Tegra 统一内存（`cudaDevAttrIntegrated == 1`）零 OOM 改造与 `/v1/stats` 监控补丁**：
   - 包括 `probe_vmm()` 非 VMM `cudaMalloc` 回退、`free_vram_bytes()` 基于 `/proc/meminfo` `MemAvailable`、`plan_moe_residency()` `pin_budget = 0`、`tier::make()` `auto` 主机停车层保护，以及 `scheduler.{h,cpp}` + `openai.cpp` 中的 `/v1/stats` `active_job` 实时推理遥测。

## 1. 编译报错根因与适配说明

| 问题点 | 根因 | 修复 |
|---|---|---|
| `weights.h`、`kv.h`、`draft.h` 等头文件中 `std::to_array<P>({...})` 在 `.cu` 报错 `#2700-D attempt to access expired storage` | `nvcc 12.2` EDG 前端在编译 libstdc++-12 `<array>` 内部的 lambda + `index_sequence` 时错误判定临时数组生命周期 | 统一改为 `std::array<P, N>{{ ... }}` 纯聚合初始化，零常量期函数调用；包含 `v0.7.0` 新增的 `PleIoPreference` 与 `Exl3DenseMode` 表 |
| `src/core/os/fs.cpp` 编译报 `IORING_OP_READ undeclared` | Ubuntu 20.04 容器内核头文件版本为 5.4（`IORING_OP_READ` 于 5.6 引入，常量值 `22`） | 条件定义 `#ifndef IORING_OP_READ` (`22`)，运行时 Tegra Linux 5.15 内核原生支持 |
| `src/core/perf.cpp` / `src/cli/doctor.h` 编译报 `<format>` 不存在 | GCC 12 libstdc++ 无 `<format>`（GCC 13 起支持） | 经 `__has_include(<format>)` 回退到 `<spdlog/fmt/fmt.h>`，并在 `CMakeLists.txt` 为 `perf.cpp` 补充 fmt 头文件路径 |

静态审计核对：
- 内联 PTX：`griddepcontrol`、`barrier.cluster`、`mbarrier.*` 均受 `__CUDA_ARCH__ >= 900` 守卫，`cvt.*e4m3x2` / FP8 MMA 受 `>= 890` 守卫，Blackwell e2m1 指令有 `SEPPIA_HAS_BLACKWELL_*` 守卫，`sm_87` 均走支持路径；
- CUDA 12.3+ / 12.8+ API（如 conditional graph nodes）均在 `CUDART_VERSION >= 12080` 守卫内，`12.2` 下自动关闭；L2 hints 等高版本特性安全降级或按驱动兼容性关闭；
- ARM64 主机侧代码无未守卫的 x86 SIMD/intrinsics。

## 2. CUDA 12.2 Toolkit / 12.1 驱动 / `sm_87` 纯 SASS

- **0 PTX**：`CMAKE_CUDA_ARCHITECTURES=87-real`（写 `87` 会嵌入 `compute_87` PTX，而 12.2 产出的 PTX 无法在 12.1 Tegra 驱动上 JIT）。`orin` preset 已固定使用 `87-real`。
- **`SEPPIA_PORTABLE_RUNTIME`（在 `orin` preset 中默认开启）**：
  - 使用 `CUDA::cudart_static` 替代动态 `libcudart.so.12`；
  - 对 CXX 链接主程序启用 `-static-libstdc++ -static-libgcc`，消除对目标机 `GLIBCXX_3.4.30` 的依赖（保持 `GLIBCXX` 导出依赖为 `0`）；
  - 在 Ubuntu 20.04 容器构建，`glibc` 最高导入符号严格不超过 `GLIBC_2.31`。
- **运行时动态依赖**：`libcublasLt.so.12`（来自 CUDA 12.2 Toolkit）部署于 `seppia` 同目录（`BUILD_RPATH=$ORIGIN`）或 `../lib`（`INSTALL_RPATH`），`libcuda.so.1` 由运行时加载目标机 Tegra 驱动。

## 3. Tegra non-VMM 与 28.73 GiB 统一内存（防重复计账 OOM）

背景：Orin 上 CPU 与 GPU 共用同一块物理 DRAM（无独立显存池）。若同时计算 VRAM 与 Host pinned 预算，总分配会超出现有物理内存引发 OOM killer。

| # | 位置 | 原行为（独显假设） | Orin 上的问题 | 修改后（仅当 `cudaDevAttrIntegrated==1`） |
|---|---|---|---|---|
| 1 | `src/core/memory.{h,cpp}` | — | — | 新增 `cuda::is_integrated(int device=-1)`，按设备缓存结果 |
| 2 | `src/core/heap.cpp` `probe_vmm()` | 报告支持 VMM 时走 `cuMemAddressReserve/Create/Map` | Tegra VMM 行为不完整，`grow()` 易抛异常 | 集成 GPU 一律视为不支持 VMM，回退 `cudaMalloc` 连续 slab，自动关闭 `--kv-grow` |
| 3 | `src/engine/live.cpp` `free_vram_bytes()` | 直接用 `cudaMemGetInfo` | 不计入可回收 page cache，且与 Host RAM 同池 | 改读 `/proc/meminfo` `MemAvailable`（按 cgroup 与 `SEPPIA_HOST_RAM_MB` 裁剪），并与 `total` 取小值 |
| 4 | `src/models/qwen4/load.cpp` `plan_moe_residency()` | 放不下时做 MoE 锁页 host 卸载或备份 | 统一内存上锁页备份只会双倍占内存 | 集成 GPU 置 `pin_budget = 0`：放不下则在加载前直接报错并提示调小 `--ctx` / `kv=seal2` |
| 5 | `src/tier/make.cpp` `tier::make()` | `auto` 模式按内存比例锁页主机 KV 停车层 | 相当于在同一块 DRAM 里自复制并不可回收 | 集成 GPU + `auto` 时跳过锁页主机层（仅保留 `--kv-disk`）；显式 `--kv-host-budget` 仍按需执行 |
| 6 | `src/models/qwen4/load.cpp` PLE 加载 | 先 `try_pin` UVA 锁页拷贝或全表预取 | `10~13 GiB` 锁页副本 + page cache 双份占满 DRAM | 默认跳过 UVA `try_pin`，走 `O_DIRECT` + `v0.7.0` 行级 `RamCache`（`--ple-io direct --ple-cache ...`）；可用 `SEPPIA_PLE_PREFAULT=1` 覆盖 |

## 4. `v0.7.0` 实机调优说明（`UD-IQ4_XS` vs `LiberShift Q4_K_S`）

1. **`--ple-cache` 容量与 `192K` 内存安全边界**：
   - `UD-IQ4_XS`（PLE 分片 `10.73 GiB`）：上游实测 `--ple-cache 512mb`（~706 万槽位）与 `768M` / `auto(1059M)` 速度差距 `<0.2%`，但能把 `192K` 最低 `MemAvailable` 稳守在 `1,630–1,757 MiB`（`768M` / `1059M` 会下探至 `1,496 / 1,482 MiB`）。
   - `LiberShift Q4_K_S`（内含 `13.11 GiB Q5_0` PLE）：权重更重，配合 `--ple-cache 256M`（~292 万槽位）+ `--quant kv=seal4,vision=int4` + `MALLOC_MMAP_THRESHOLD_=131072`，在 `192K (190,422 tok)` 下可稳留 **`min_MemAvail = 1,898 MiB`**（`1024M` 会触发懒缺页大幅挤压余量）。
2. **`DFlash2-Agent` 与内置 `MTP` 参数选择**：
   - 使用外置 `dari-ai/Qwen4-35B-A3B-DFlash2-Agent`（753.7 MiB BF16 → 自动 `int8`，`heap=358.8 MiB`）时，免载内置 MTP 权重，单次前向并行起草 `6` 个 token（`--draft-tokens 6` 在 16 SM 上比 `7` 更快 `4.8%~12.6%`）；
   - 使用内置 MTP 时，设置 `--draft-tokens 6 --min-confidence 0.75` 可在低置信中文输出时提前止损无效验证，中文热解码提升明显（`67.45 → 74.61 tok/s`）。
3. **系统级分配器与 I/O 优化**：
   - `MALLOC_ARENA_MAX=2` + `MALLOC_MMAP_THRESHOLD_=131072`：减少线程 glibc arena 碎片并及时 `munmap` 临时预填充缓冲；
   - `echo none > /sys/block/<ple_blkdev>/queue/scheduler`：对虚拟块设备上的 `O_DIRECT` 小随机读关闭多余 I/O 队列调度。

## 5. 改动文件清单（21 个文件）

```
CMakeLists.txt                   SEPPIA_PORTABLE_RUNTIME、SEPPIA_CUDART、perf.cpp fmt include 兼容
CMakePresets.json                新增 "orin" configure/build preset（87-real，portable runtime）
include/seppia/{weights,kv,draft,gpu,edit,engine}.h, src/models/common/model.h
                                 std::to_array → std::array<T,N>{{...}} 聚合初始化
src/cli/doctor.h                 __has_include(<format>) → <spdlog/fmt/fmt.h> 回退
src/core/os/fs.cpp               #ifndef IORING_OP_READ 22（Ubuntu 20.04 5.4 内核头兼容）
src/core/perf.cpp                __has_include(<format>) → <spdlog/fmt/fmt.h> 回退
src/core/memory.{h,cpp}          cuda::is_integrated() 集成显卡检测
src/core/heap.cpp                集成显卡视为不支持 VMM（自动回退 cudaMalloc slab）
src/engine/live.cpp              统一内存 MemAvailable 空闲口径；VMM 提示更新
src/engine/scheduler.{h,cpp}     /v1/stats active_job（phase、prefill/decode 耗时、emitted_tokens）
src/serve/openai.cpp             /v1/stats 输出 active_job 与实时 kv.used_tokens
src/models/qwen4/load.cpp        统一内存下 MoE pin_budget=0 保护；auto PLE 跳过 UVA try_pin 走 direct
src/tier/make.cpp                统一内存下 auto 主机 KV 停车层改为只用磁盘
```

## 6. 编译与自动化 CI（GitHub Actions）

[`build-orin.yml`](../.github/workflows/build-orin.yml) 先在 x86_64 验证上游提交、补丁和 PLE 哈希，再用 `ubuntu-24.04-arm` 和 CUDA 12.2 容器编译。合并请求更新时，GitHub Actions 会取消该请求上已被新提交取代的运行。

```bash
git apply /path/to/patches/seppia-orin-sm87.patch      # 在基线 5a16f30e 源码根目录执行

CC=gcc-12 CXX=g++-12 CUDAHOSTCXX=g++-12 cmake --preset orin \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.2/bin/nvcc
cmake --build --preset orin --target seppia -j"$(nproc)"
strip --strip-unneeded build/orin/seppia

bash /path/to/seppia-orin-sm87/scripts/check-orin-binary.sh build/orin/seppia
bash /path/to/seppia-orin-sm87/scripts/package-orin.sh pack build/orin/seppia dist
bash /path/to/seppia-orin-sm87/scripts/package-orin.sh verify dist
```

验收脚本检查 AArch64、仅含 `sm_87` SASS、无 PTX、glibc ≤ 2.31 和静态链接 `libstdc++`。打包脚本固定归档的排序、时间戳和所有者，以便相同输入生成相同归档。标签发布前再次校验下载的归档和其中的可执行文件。

## 7. 目标机运行与日志自检

```bash
# 运行前将 seppia 与 CUDA 12.2 的 libcublasLt.so.12 放在同一目录或 LD_LIBRARY_PATH
./seppia doctor
```

启动日志应包含以下关键信息：
- `cuda: VMM unavailable on device (e.g. Windows TCC, Tegra iGPU)`：非 VMM 回退生效；
- `qwen4: PLE io=direct (... unbuffered SSD, ... RAM cache, ... slots)`：原生 `O_DIRECT` + `RamCache` 生效；
- `auto host KV parking disabled: integrated GPU shares host RAM`：锁页主机 KV 停车层已禁用；
- 不应出现 `MoE offload` / `pinned host RAM for MoE offload`；若提示 `"needs X MiB more than the Y MiB unified memory budget"`，请调小 `--ctx`、`--ple-cache` 或改用 `kv=seal2` / `vision=int4`。

可调开关汇总（统一内存相关）：

| 开关 | 作用 |
|---|---|
| `--ple-io direct --ple-cache <SIZE>` | 推荐生产路径：`O_DIRECT` + 指定容量行级 `RamCache`（10 GiB PLE 推荐 `512mb`，13 GiB PLE 长上下文推荐 `256M`） |
| `SEPPIA_PLE_PREFAULT=1` | 强制恢复 PLE 的内存常驻（UVA 锁页或 mmap 预取，大体积 PLE + 长上下文不建议开启） |
| `--kv-host-budget SIZE` | 强制开启指定大小的锁页主机 KV 层（会占用统一内存，慎用） |
| `SEPPIA_HOST_RAM_MB=N` | 人为限定规划时可见的主机内存（可为系统其他进程预留安全边界） |
| `--vram-budget SIZE` | 进一步收紧规划预算 |
