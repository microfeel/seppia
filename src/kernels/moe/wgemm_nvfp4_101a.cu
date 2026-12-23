#define SEPPIA_NVFP4_NS nvfp4_101a
#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM101A_FAMILY
#error "wgemm_nvfp4_101a.cu requires sm_101a"
#endif

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/nvfp4_quant.cuh"
#include "kernels/moe/common.cuh"

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/bfloat16.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/kernel_hardware_info.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

using CutlassProblemShape = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>;
using CutlassElementInput = cutlass::float_e2m1_t;
using CutlassElementSF = cutlass::float_ue4m3_t;
using CutlassElementA = cutlass::nv_float4_t<CutlassElementInput>;
using CutlassElementB = cutlass::nv_float4_t<CutlassElementInput>;
using CutlassElementC = cutlass::bfloat16_t;
using CutlassElementD = CutlassElementC;
using CutlassElementAccumulator = float;
using CutlassLayoutA = cutlass::layout::RowMajor;
using CutlassLayoutB = cutlass::layout::ColumnMajor;
using CutlassLayoutC = cutlass::layout::RowMajor;
using CutlassArchTag = cutlass::arch::Sm100;
using CutlassOperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
using CutlassClusterShape = cute::Shape<int32_t, int32_t, cute::_1>;
using CutlassMmaTileShape = cute::Shape<cute::_256, cute::_256, cute::_256>;
using CutlassKernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecialized2SmNvf4Sm100;
using CutlassEpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecialized2Sm;

constexpr int kCutlassAlignmentA = 32;
constexpr int kCutlassAlignmentB = 32;
constexpr int kCutlassAlignmentC = 128 / cutlass::sizeof_bits<CutlassElementC>::value;
constexpr int kCutlassAlignmentD = kCutlassAlignmentC;

using CutlassCollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    CutlassArchTag, CutlassOperatorClass, CutlassMmaTileShape, CutlassClusterShape,
    cute::Shape<cute::_128, cute::_64>, CutlassElementAccumulator, CutlassElementAccumulator,
    CutlassElementC, CutlassLayoutC*, kCutlassAlignmentC, CutlassElementD, CutlassLayoutC*,
    kCutlassAlignmentD, CutlassEpilogueSchedule>::CollectiveOp;

using CutlassCollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    CutlassArchTag, CutlassOperatorClass, CutlassElementA, CutlassLayoutA*, kCutlassAlignmentA,
    CutlassElementB, CutlassLayoutB*, kCutlassAlignmentB, CutlassElementAccumulator,
    CutlassMmaTileShape, CutlassClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CutlassCollectiveEpilogue::SharedStorage))>,
    CutlassKernelSchedule>::CollectiveOp;

using CutlassGemmKernel =
    cutlass::gemm::kernel::GemmUniversal<CutlassProblemShape, CutlassCollectiveMainloop,
                                         CutlassCollectiveEpilogue>;
using CutlassGemm = cutlass::gemm::device::GemmUniversalAdapter<CutlassGemmKernel>;

using CutlassStrideA = typename CutlassGemmKernel::InternalStrideA;
using CutlassStrideB = typename CutlassGemmKernel::InternalStrideB;
using CutlassStrideC = typename CutlassGemmKernel::InternalStrideC;
using CutlassStrideD = typename CutlassGemmKernel::InternalStrideD;
using CutlassLayoutSFA = typename CutlassGemmKernel::CollectiveMainloop::InternalLayoutSFA;
using CutlassLayoutSFB = typename CutlassGemmKernel::CollectiveMainloop::InternalLayoutSFB;
using CutlassBlockScaledConfig =
    typename CutlassGemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
using CutlassElementOutput = typename CutlassGemm::EpilogueOutputOp::ElementOutput;
using CutlassPtrElementA = typename CutlassGemm::ElementA;
using CutlassPtrElementB = typename CutlassGemm::ElementB;

static_assert(sizeof(CutlassElementC) == 2, "expected BF16 C/D element");

__host__ __device__ inline std::size_t nvfp4_sf_offset(int row, int kb, int n_blks) {
    return static_cast<std::size_t>(row & 31) * 16u +
           static_cast<std::size_t>((row >> 5) & 3) * 4u +
           static_cast<std::size_t>(row >> 7) * static_cast<std::size_t>(n_blks) * 128u +
           static_cast<std::size_t>(kb & 3) +
           static_cast<std::size_t>(kb >> 2) * 512u;
}

struct PlanArgs {
    const TileDesc* tiles;
    const int32_t* tiles_n;
    const uint8_t* codes;
    uint8_t* a_codes;
    uint8_t* a_scales;
    float* a_factors;
    uint16_t* c_out;
    uint8_t* b_scales_packed;
    int32_t* row_pair;
    int32_t* row_base;
    int32_t* row_expert;
    CutlassProblemShape::UnderlyingProblemShape* problems;
    const CutlassPtrElementA** ptr_A;
    const CutlassPtrElementB** ptr_B;
    const CutlassElementSF** ptr_SFA;
    const CutlassElementSF** ptr_SFB;
    const CutlassElementC** ptr_C;
    CutlassElementOutput** ptr_D;
    CutlassStrideA* stride_A;
    CutlassStrideB* stride_B;
    CutlassStrideC* stride_C;
    CutlassStrideD* stride_D;
    CutlassLayoutSFA* layout_SFA;
    CutlassLayoutSFB* layout_SFB;
    int32_t* total_pad_rows;
    int32_t* max_active_expert;
    int experts;
    int N;
    int K;
    int n_blks;
    int code_row_bytes;
};

constexpr int kMaxPlanExperts = 1024;

__global__ void __launch_bounds__(256)
build_nvfp4_plan_kernel(PlanArgs a) {
    __shared__ int32_t sh_cnt[kMaxPlanExperts];
    __shared__ int32_t sh_begin[kMaxPlanExperts];
    __shared__ int32_t sh_pad[kMaxPlanExperts];
    __shared__ int32_t sh_off[kMaxPlanExperts];
    __shared__ int32_t sh_max_expert;
    const int tid = static_cast<int>(threadIdx.x);
    const int experts = a.experts;
    if (experts <= 0 || experts > kMaxPlanExperts) return;
    for (int e = tid; e < experts; e += static_cast<int>(blockDim.x)) {
        sh_cnt[e] = 0;
        sh_begin[e] = 0x7fffffff;
    }
    if (tid == 0) sh_max_expert = -1;
    __syncthreads();
    const int tn = *a.tiles_n;
    for (int i = tid; i < tn; i += static_cast<int>(blockDim.x)) {
        const TileDesc t = a.tiles[i];
        if (t.pairs <= 0 || t.expert < 0 || t.expert >= experts) continue;
        atomicAdd(&sh_cnt[t.expert], t.pairs);
        atomicMin(&sh_begin[t.expert], t.pair_begin);
        atomicMax(&sh_max_expert, t.expert);
    }
    __syncthreads();
    if (tid == 0) {
        int running = 0;
        for (int e = 0; e < experts; ++e) {
            const int c = sh_cnt[e];
            const int pad = ((c + 127) / 128) * 128;
            sh_pad[e] = pad;
            sh_off[e] = running;
            if (c == 0) sh_begin[e] = 0;
            running += pad;
        }
        *a.total_pad_rows = running;
        *a.max_active_expert = sh_max_expert + 1;
    }
    __syncthreads();
    for (int e = tid; e < experts; e += static_cast<int>(blockDim.x)) {
        const int M = sh_cnt[e];
        const int pad = sh_pad[e];
        const int off = sh_off[e];
        const int begin = M > 0 ? sh_begin[e] : 0;
        const int layout_m = M > 0 ? M : 128;
        a.problems[e] = cute::make_shape(M, a.N, a.K);
        const std::size_t active_e = M > 0 ? static_cast<std::size_t>(e) : 0u;
        a.ptr_A[e] = reinterpret_cast<const CutlassPtrElementA*>(
            a.a_codes + static_cast<std::size_t>(off) * a.code_row_bytes);
        a.ptr_B[e] = reinterpret_cast<const CutlassPtrElementB*>(
            a.codes + active_e * a.N * a.code_row_bytes);
        a.ptr_SFA[e] = reinterpret_cast<const CutlassElementSF*>(
            a.a_scales + static_cast<std::size_t>(off) * a.n_blks);
        a.ptr_SFB[e] = reinterpret_cast<const CutlassElementSF*>(
            a.b_scales_packed + active_e * a.N * a.n_blks);
        a.ptr_C[e] = reinterpret_cast<const CutlassElementC*>(
            a.c_out + static_cast<std::size_t>(off) * a.N);
        a.ptr_D[e] = reinterpret_cast<CutlassElementOutput*>(
            a.c_out + static_cast<std::size_t>(off) * a.N);
        a.stride_A[e] = cutlass::make_cute_packed_stride(CutlassStrideA{}, {layout_m, a.K, 1});
        a.stride_B[e] = cutlass::make_cute_packed_stride(CutlassStrideB{}, {a.N, a.K, 1});
        a.stride_C[e] = cutlass::make_cute_packed_stride(CutlassStrideC{}, {layout_m, a.N, 1});
        a.stride_D[e] = cutlass::make_cute_packed_stride(CutlassStrideD{}, {layout_m, a.N, 1});
        a.layout_SFA[e] = CutlassBlockScaledConfig::tile_atom_to_shape_SFA(
            cute::make_shape(layout_m, a.N, a.K, 1));
        a.layout_SFB[e] = CutlassBlockScaledConfig::tile_atom_to_shape_SFB(
            cute::make_shape(layout_m, a.N, a.K, 1));
        for (int r = 0; r < pad; ++r) {
            const int row = off + r;
            a.row_base[row] = off;
            a.row_expert[row] = e;
            a.row_pair[row] = r < M ? begin + r : -1;
        }
    }
}

__global__ void gather_nvfp4_rows_kernel(
    const uint8_t* __restrict__ q_codes, const uint8_t* __restrict__ q_scales,
    const float* __restrict__ q_factors, const int32_t* __restrict__ pair_token,
    const int32_t* __restrict__ row_pair, const int32_t* __restrict__ row_base,
    const int32_t* __restrict__ total_pad_rows, uint8_t* __restrict__ a_codes,
    uint8_t* __restrict__ a_scales, float* __restrict__ a_factors, int k_cols) {
    const int total = *total_pad_rows;
    const int n_blks = k_cols / 16;
    const int code_row_bytes = k_cols / 2;
    for (int row_id = static_cast<int>(blockIdx.x); row_id < total;
         row_id += static_cast<int>(gridDim.x)) {
        const int pair = row_pair[row_id];
        if (pair < 0) continue;
        const int src_row = (pair_token != nullptr) ? __ldg(pair_token + pair) : pair;
        const int base = row_base[row_id];
        const int local = row_id - base;
        const uint8_t* src_codes = q_codes + static_cast<std::size_t>(src_row) * code_row_bytes;
        uint8_t* dst_codes = a_codes + static_cast<std::size_t>(row_id) * code_row_bytes;
        const uint8_t* src_scales = q_scales + static_cast<std::size_t>(src_row) * n_blks;
        uint8_t* dst_scales = a_scales + static_cast<std::size_t>(base) * n_blks;
        for (int kb = static_cast<int>(threadIdx.x); kb < n_blks;
             kb += static_cast<int>(blockDim.x)) {
            const uint2 v =
                *reinterpret_cast<const uint2*>(src_codes + static_cast<std::size_t>(kb) * 8u);
            *reinterpret_cast<uint2*>(dst_codes + static_cast<std::size_t>(kb) * 8u) = v;
            dst_scales[nvfp4_sf_offset(local, kb, n_blks)] = src_scales[kb];
        }
        if (threadIdx.x == 0) a_factors[row_id] = q_factors[src_row];
    }
}

__global__ void __launch_bounds__(256)
repack_nvfp4_scales_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                           const int32_t* __restrict__ max_active, int experts, int rows,
                           int k_cols) {
    const int n_blks = k_cols / 16;
    const long long per = static_cast<long long>(rows) * n_blks;
    const int active = *max_active;
    const int act = active < 0 ? 0 : (active > experts ? experts : active);
    if ((rows & 127) != 0 || (n_blks & 3) != 0) {
        // Generic scalar fallback for unusual shapes.
        const long long total = per * static_cast<long long>(act);
        for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
            const int e = static_cast<int>(idx / per);
            const long long rem = idx % per;
            const int row = static_cast<int>(rem / n_blks);
            const int kb = static_cast<int>(rem % n_blks);
            dst[static_cast<long long>(e) * per +
                static_cast<long long>(nvfp4_sf_offset(row, kb, n_blks))] = src[idx];
        }
        return;
    }
    // Vectorized path: 4 rows (r, r+32, r+64, r+96) x 4 scale bytes (kb0..kb0+3)
    // form one contiguous 16-byte uint4 in the 128x4 swizzled destination.
    const int row_groups = rows >> 7;
    const int kb_groups = n_blks >> 2;
    const long long tasks_per_expert =
        static_cast<long long>(row_groups) * kb_groups * 32ll;
    const long long total = tasks_per_expert * static_cast<long long>(act);
    for (long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         tid < total; tid += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int e = static_cast<int>(tid / tasks_per_expert);
        const long long rem = tid % tasks_per_expert;
        const int rg = static_cast<int>(rem / (kb_groups * 32));
        const int r2 = static_cast<int>(rem % (kb_groups * 32));
        const int kg = r2 >> 5;
        const int rmod = r2 & 31;
        const int row0 = rg * 128 + rmod;
        const int kb0 = kg * 4;
        const uint8_t* s = src + static_cast<long long>(e) * per;
        uint8_t* d = dst + static_cast<long long>(e) * per;
        const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(
            s + static_cast<std::size_t>(row0) * n_blks + kb0));
        const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(
            s + static_cast<std::size_t>(row0 + 32) * n_blks + kb0));
        const uint32_t w2 = __ldg(reinterpret_cast<const uint32_t*>(
            s + static_cast<std::size_t>(row0 + 64) * n_blks + kb0));
        const uint32_t w3 = __ldg(reinterpret_cast<const uint32_t*>(
            s + static_cast<std::size_t>(row0 + 96) * n_blks + kb0));
        const std::size_t doff = static_cast<std::size_t>(rg) * n_blks * 128u +
                                 static_cast<std::size_t>(kg) * 512u +
                                 static_cast<std::size_t>(rmod) * 16u;
        *reinterpret_cast<uint4*>(d + doff) = make_uint4(w0, w1, w2, w3);
    }
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __bfloat162float(__ushort_as_bfloat16(b));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_local(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

template <bool k_softcap>
__global__ void post_up_nvfp4_kernel(const uint16_t* __restrict__ c_bf16,
                                     const float* __restrict__ a_factors,
                                     const float* __restrict__ w_factors,
                                     const int32_t* __restrict__ row_pair,
                                     const int32_t* __restrict__ row_expert,
                                     const int32_t* __restrict__ total_pad_rows,
                                     uint16_t* __restrict__ act_bf16, int inter,
                                     float swiglu_limit) {
    const int total = *total_pad_rows;
    const int chunks = inter >> 2;
    const uint16_t* src_all = c_bf16;
    for (int row = static_cast<int>(blockIdx.x); row < total;
         row += static_cast<int>(gridDim.x)) {
        const int pair = row_pair[row];
        if (pair < 0) continue;
        const int e = row_expert[row];
        const float scale = a_factors[row] * __ldg(w_factors + e);
        const uint16_t* src = src_all + static_cast<std::size_t>(row) * (2 * inter);
        uint16_t* dst = act_bf16 + static_cast<std::size_t>(pair) * inter;
        for (int chunk = static_cast<int>(threadIdx.x); chunk < chunks;
             chunk += static_cast<int>(blockDim.x)) {
            const uint4 v = *reinterpret_cast<const uint4*>(src + chunk * 8);
            const uint16_t* vb = reinterpret_cast<const uint16_t*>(&v);
            uint16_t out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = bf16_bits_to_f32(vb[2 * j]) * scale;
                const float u = bf16_bits_to_f32(vb[2 * j + 1]) * scale;
                out[j] = f32_to_bf16_bits_local(swiglu_act<k_softcap>(g, u, swiglu_limit));
            }
            *reinterpret_cast<uint2*>(dst + chunk * 4) =
                *reinterpret_cast<const uint2*>(out);
        }
    }
}

__global__ void post_down_nvfp4_kernel(const uint16_t* __restrict__ c_bf16,
                                       const float* __restrict__ a_factors,
                                       const float* __restrict__ w_factors,
                                       const int32_t* __restrict__ row_pair,
                                       const int32_t* __restrict__ row_expert,
                                       const int32_t* __restrict__ pair_dst,
                                       const int32_t* __restrict__ total_pad_rows,
                                       uint16_t* __restrict__ out_bf16, int hidden) {
    const int total = *total_pad_rows;
    const int chunks = hidden >> 3;
    const uint16_t* src_all = c_bf16;
    for (int row = static_cast<int>(blockIdx.x); row < total;
         row += static_cast<int>(gridDim.x)) {
        const int pair = row_pair[row];
        if (pair < 0) continue;
        const int e = row_expert[row];
        const float scale = a_factors[row] * __ldg(w_factors + e);
        const int dst_slot = __ldg(pair_dst + pair);
        const uint16_t* src = src_all + static_cast<std::size_t>(row) * hidden;
        uint16_t* dst = out_bf16 + static_cast<std::size_t>(dst_slot) * hidden;
        for (int chunk = static_cast<int>(threadIdx.x); chunk < chunks;
             chunk += static_cast<int>(blockDim.x)) {
            const uint4 v = *reinterpret_cast<const uint4*>(src + chunk * 8);
            const uint16_t* vb = reinterpret_cast<const uint16_t*>(&v);
            uint16_t out[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out[j] = f32_to_bf16_bits_local(bf16_bits_to_f32(vb[j]) * scale);
            }
            *reinterpret_cast<uint4*>(dst + chunk * 8) =
                *reinterpret_cast<const uint4*>(out);
        }
    }
}

struct Nvfp4PlanState {
    cudaStream_t last_stream = nullptr;
    int cap_tokens = 0;
    int experts = 0;
    int hidden = 0;
    int inter = 0;
    int max_pad_rows = 0;

    uint8_t* a_codes = nullptr;
    uint8_t* a_scales = nullptr;
    float* a_factors = nullptr;
    uint16_t* c_out = nullptr;
    uint8_t* b_scales_packed = nullptr;
    int32_t* row_pair = nullptr;
    int32_t* row_base = nullptr;
    int32_t* row_expert = nullptr;
    int32_t* total_pad_rows = nullptr;
    int32_t* max_active_expert = nullptr;

    CutlassProblemShape::UnderlyingProblemShape* problems = nullptr;
    const CutlassPtrElementA** ptr_A = nullptr;
    const CutlassPtrElementB** ptr_B = nullptr;
    const CutlassElementSF** ptr_SFA = nullptr;
    const CutlassElementSF** ptr_SFB = nullptr;
    const CutlassElementC** ptr_C = nullptr;
    CutlassElementOutput** ptr_D = nullptr;
    CutlassStrideA* stride_A = nullptr;
    CutlassStrideB* stride_B = nullptr;
    CutlassStrideC* stride_C = nullptr;
    CutlassStrideD* stride_D = nullptr;
    CutlassLayoutSFA* layout_SFA = nullptr;
    CutlassLayoutSFB* layout_SFB = nullptr;
    void* cutlass_ws = nullptr;
    std::size_t cutlass_ws_bytes = 0;

    ~Nvfp4PlanState() { release(); }

    void release() {
        auto free_one = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        free_one(a_codes);
        free_one(a_scales);
        free_one(a_factors);
        free_one(c_out);
        free_one(b_scales_packed);
        free_one(row_pair);
        free_one(row_base);
        free_one(row_expert);
        free_one(total_pad_rows);
        free_one(max_active_expert);
        free_one(problems);
        free_one(ptr_A);
        free_one(ptr_B);
        free_one(ptr_SFA);
        free_one(ptr_SFB);
        free_one(ptr_C);
        free_one(ptr_D);
        free_one(stride_A);
        free_one(stride_B);
        free_one(stride_C);
        free_one(stride_D);
        free_one(layout_SFA);
        free_one(layout_SFB);
        free_one(cutlass_ws);
        cutlass_ws_bytes = 0;
        cap_tokens = 0;
        experts = hidden = inter = max_pad_rows = 0;
    }

    template <class T>
    static void alloc_one(T*& p, std::size_t count) {
        const std::size_t bytes = sizeof(T) * (count == 0 ? 1 : count);
        void* raw = nullptr;
        CUDA_CHECK(cudaMalloc(&raw, bytes));
        p = static_cast<T*>(raw);
    }

    bool ensure(int tokens, const Shape& shape, int N, int K, int n_blks) {
        const bool same = cap_tokens > 0 && experts == shape.experts && hidden == shape.hidden &&
                          inter == shape.inter;
        if (same && tokens <= cap_tokens && a_codes != nullptr) return false;
        const int new_cap = std::max(tokens, 4096);
        if (same && new_cap <= cap_tokens && a_codes != nullptr) return false;
        release();
        cap_tokens = new_cap;
        experts = shape.experts;
        hidden = shape.hidden;
        inter = shape.inter;
        max_pad_rows = cap_tokens * shape.top_k + 127 * experts;
        const std::size_t code_row_bytes = static_cast<std::size_t>(K / 2);
        alloc_one(a_codes, static_cast<std::size_t>(max_pad_rows) * code_row_bytes);
        alloc_one(a_scales, static_cast<std::size_t>(max_pad_rows) * n_blks);
        alloc_one(a_factors, static_cast<std::size_t>(max_pad_rows));
        alloc_one(c_out, static_cast<std::size_t>(max_pad_rows) * N);
        alloc_one(b_scales_packed, static_cast<std::size_t>(experts) * N * n_blks);
        alloc_one(row_pair, static_cast<std::size_t>(max_pad_rows));
        alloc_one(row_base, static_cast<std::size_t>(max_pad_rows));
        alloc_one(row_expert, static_cast<std::size_t>(max_pad_rows));
        alloc_one(total_pad_rows, 1);
        alloc_one(max_active_expert, 1);
        alloc_one(problems, static_cast<std::size_t>(experts));
        alloc_one(ptr_A, static_cast<std::size_t>(experts));
        alloc_one(ptr_B, static_cast<std::size_t>(experts));
        alloc_one(ptr_SFA, static_cast<std::size_t>(experts));
        alloc_one(ptr_SFB, static_cast<std::size_t>(experts));
        alloc_one(ptr_C, static_cast<std::size_t>(experts));
        alloc_one(ptr_D, static_cast<std::size_t>(experts));
        alloc_one(stride_A, static_cast<std::size_t>(experts));
        alloc_one(stride_B, static_cast<std::size_t>(experts));
        alloc_one(stride_C, static_cast<std::size_t>(experts));
        alloc_one(stride_D, static_cast<std::size_t>(experts));
        alloc_one(layout_SFA, static_cast<std::size_t>(experts));
        alloc_one(layout_SFB, static_cast<std::size_t>(experts));
        return true;
    }
};

template <bool k_is_up>
void run_grouped_nvfp4_101a(const void* codes, const void* scales, const float* factors,
                            GateUpLayout layout, ExpertLayout exp_layout,
                            const uint8_t* q_codes, const uint8_t* q_scales,
                            const float* q_factors, int tokens, const RouteWork& work,
                            uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream) {
    (void)layout;
    (void)exp_layout;
    const Shape& shape = work.shape;
    const int hidden = shape.hidden;
    const int inter = shape.inter;
    const int experts = shape.experts;
    const int K = k_is_up ? hidden : inter;
    const int N = k_is_up ? (2 * inter) : hidden;
    const int n_blks = K / 16;
    const int code_row_bytes = K / 2;
    SEPPIA_CHECK(tokens > 0, "wgemm_nvfp4_101a: tokens must be > 0");
    SEPPIA_CHECK(work.tiles != nullptr && work.tiles_n != nullptr,
                 "wgemm_nvfp4_101a: null tiles");
    SEPPIA_CHECK(codes != nullptr && scales != nullptr && factors != nullptr &&
                     q_codes != nullptr && q_scales != nullptr && q_factors != nullptr &&
                     out_bf16 != nullptr,
                 "wgemm_nvfp4_101a: null argument");
    SEPPIA_CHECK(experts > 0 && experts <= kMaxPlanExperts,
                 "wgemm_nvfp4_101a: unsupported expert count");

    // Opt-in sub-phase timing (SEPPIA_PHASE_TIMING=1): prep(plan+repack+gather) /
    // cutlass gemm / post, accumulated per instantiation and printed every 40 calls.
    const bool t_on = []() {
        const char* v = std::getenv("SEPPIA_PHASE_TIMING");
        return v != nullptr && v[0] != '0' && v[0] != '\0';
    }();
    static cudaEvent_t t_ev[12]{};
    static bool t_inited = false;
    static double t_acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};  // plan,repack,gather,gemm,post,wall
    static double h_acc[5] = {0.0, 0.0, 0.0, 0.0, 0.0};     // prefix,can,ws,init,run
    static int t_calls = 0;
    auto t_wall0 = std::chrono::steady_clock::now();
    auto t_begin = [&](int idx) {
        if (!t_on) return;
        if (!t_inited) {
            for (auto& e : t_ev) CUDA_CHECK(cudaEventCreate(&e));
            t_inited = true;
        }
        CUDA_CHECK(cudaEventRecord(t_ev[idx * 2], stream));
    };
    auto t_end = [&](int idx) {
        if (!t_on) return;
        CUDA_CHECK(cudaEventRecord(t_ev[idx * 2 + 1], stream));
        CUDA_CHECK(cudaEventSynchronize(t_ev[idx * 2 + 1]));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t_ev[idx * 2], t_ev[idx * 2 + 1]));
        t_acc[idx] += static_cast<double>(ms);
    };

    static std::mutex state_mtx;
    std::lock_guard<std::mutex> state_lock(state_mtx);
    static Nvfp4PlanState state;
    if (state.last_stream != nullptr && state.last_stream != stream) {
        CUDA_CHECK(cudaStreamSynchronize(state.last_stream));
    }
    state.last_stream = stream;
    state.ensure(tokens, shape, N, K, n_blks);

    const std::size_t per_expert_scales =
        static_cast<std::size_t>(N) * static_cast<std::size_t>(n_blks);

    PlanArgs pa{};
    pa.tiles = work.tiles;
    pa.tiles_n = work.tiles_n;
    pa.codes = static_cast<const uint8_t*>(codes);
    pa.a_codes = state.a_codes;
    pa.a_scales = state.a_scales;
    pa.a_factors = state.a_factors;
    pa.c_out = state.c_out;
    pa.b_scales_packed = state.b_scales_packed;
    pa.row_pair = state.row_pair;
    pa.row_base = state.row_base;
    pa.row_expert = state.row_expert;
    pa.problems = state.problems;
    pa.ptr_A = state.ptr_A;
    pa.ptr_B = state.ptr_B;
    pa.ptr_SFA = state.ptr_SFA;
    pa.ptr_SFB = state.ptr_SFB;
    pa.ptr_C = state.ptr_C;
    pa.ptr_D = state.ptr_D;
    pa.stride_A = state.stride_A;
    pa.stride_B = state.stride_B;
    pa.stride_C = state.stride_C;
    pa.stride_D = state.stride_D;
    pa.layout_SFA = state.layout_SFA;
    pa.layout_SFB = state.layout_SFB;
    pa.total_pad_rows = state.total_pad_rows;
    pa.max_active_expert = state.max_active_expert;
    pa.experts = experts;
    pa.N = N;
    pa.K = K;
    pa.n_blks = n_blks;
    pa.code_row_bytes = code_row_bytes;

    t_begin(0);
    build_nvfp4_plan_kernel<<<1, 256, 0, stream>>>(pa);
    CUDA_CHECK(cudaGetLastError());
    t_end(0);

    t_begin(1);
    {
        const long long total =
            static_cast<long long>(experts) * static_cast<long long>(per_expert_scales);
        int blocks = static_cast<int>((total + 255) / 256);
        if (blocks > 8192) blocks = 8192;
        repack_nvfp4_scales_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const uint8_t*>(scales), state.b_scales_packed,
            state.max_active_expert, experts, N, K);
        CUDA_CHECK(cudaGetLastError());
    }
    t_end(1);

    t_begin(2);
    const int row_blocks = std::min(state.max_pad_rows, 1024);
    gather_nvfp4_rows_kernel<<<row_blocks, 128, 0, stream>>>(
        q_codes, q_scales, q_factors, k_is_up ? work.pair_token : nullptr, state.row_pair,
        state.row_base, state.total_pad_rows, state.a_codes, state.a_scales, state.a_factors, K);
    CUDA_CHECK(cudaGetLastError());
    t_end(2);

    cutlass::KernelHardwareInfo hw_info{};
    int device_id = 0;
    CUDA_CHECK(cudaGetDevice(&device_id));
    hw_info.device_id = device_id;
    hw_info.sm_count = policy.sms > 0 ? policy.sms : 14;
    hw_info.cluster_shape = dim3(2, 1, 1);
    hw_info.cluster_shape_fallback = dim3(2, 1, 1);

    typename CutlassGemm::GemmKernel::TileSchedulerArguments scheduler{};
    scheduler.raster_order = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN;
    scheduler.max_swizzle_size = 1;

    typename CutlassGemm::Arguments arguments;
    decltype(arguments.epilogue.thread) fusion_args;
    fusion_args.alpha_ptr = nullptr;
    fusion_args.beta_ptr = nullptr;
    fusion_args.alpha = 1.0f;
    fusion_args.beta = 0.0f;
    fusion_args.alpha_ptr_array = nullptr;
    fusion_args.beta_ptr_array = nullptr;
    fusion_args.dAlpha = {cute::_0{}, cute::_0{}, 0};
    fusion_args.dBeta = {cute::_0{}, cute::_0{}, 0};

    arguments = typename CutlassGemm::Arguments{
        cutlass::gemm::GemmUniversalMode::kGrouped,
        {experts, state.problems, nullptr},
        {state.ptr_A, state.stride_A, state.ptr_B, state.stride_B, state.ptr_SFA, state.layout_SFA,
         state.ptr_SFB, state.layout_SFB},
        {fusion_args, state.ptr_C, state.stride_C, state.ptr_D, state.stride_D},
        hw_info,
        scheduler};

    static CutlassGemm gemm;
    auto h_c0 = std::chrono::steady_clock::now();
    if (t_on) {
        h_acc[0] += std::chrono::duration<double, std::milli>(h_c0 - t_wall0).count();
    }
    auto status = gemm.can_implement(arguments);
    SEPPIA_CHECK(status == cutlass::Status::kSuccess,
                 "wgemm_nvfp4_101a: CUTLASS can_implement failed");
    auto h_c1 = std::chrono::steady_clock::now();
    const std::size_t ws_size = CutlassGemm::get_workspace_size(arguments);
    auto h_c2 = std::chrono::steady_clock::now();
    if (t_on) {
        h_acc[1] += std::chrono::duration<double, std::milli>(h_c1 - h_c0).count();
        h_acc[2] += std::chrono::duration<double, std::milli>(h_c2 - h_c1).count();
    }
    if (ws_size > state.cutlass_ws_bytes) {
        if (state.cutlass_ws != nullptr) CUDA_CHECK(cudaFree(state.cutlass_ws));
        CUDA_CHECK(cudaMalloc(&state.cutlass_ws, ws_size));
        state.cutlass_ws_bytes = ws_size;
    }
    t_begin(3);
    auto h_c3 = std::chrono::steady_clock::now();
    status = gemm.initialize(arguments, state.cutlass_ws, stream);
    if (status != cutlass::Status::kSuccess) {
        std::size_t free_b = 0, total_b = 0;
        (void)cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr,
                     "[nvfp4_101a] initialize failed status=%d tokens=%d N=%d K=%d experts=%d ws=%zu free=%zuMiB total=%zuMiB err=%d\n",
                     static_cast<int>(status), tokens, N, K, experts, ws_size,
                     free_b >> 20, total_b >> 20, static_cast<int>(cudaGetLastError()));
    }
    SEPPIA_CHECK(status == cutlass::Status::kSuccess,
                 "wgemm_nvfp4_101a: CUTLASS initialize failed");
    auto h_c4 = std::chrono::steady_clock::now();
    status = gemm.run(stream);
    SEPPIA_CHECK(status == cutlass::Status::kSuccess,
                 "wgemm_nvfp4_101a: CUTLASS run failed");
    auto h_c5 = std::chrono::steady_clock::now();
    if (t_on) {
        h_acc[3] += std::chrono::duration<double, std::milli>(h_c4 - h_c3).count();
        h_acc[4] += std::chrono::duration<double, std::milli>(h_c5 - h_c4).count();
    }
    t_end(3);

    const int post_blocks = std::min(state.max_pad_rows, 1024);
    t_begin(4);
    if constexpr (k_is_up) {
        if (shape.softcap_act) {
            post_up_nvfp4_kernel<true><<<post_blocks, 128, 0, stream>>>(
                state.c_out, state.a_factors, factors, state.row_pair, state.row_expert,
                state.total_pad_rows, out_bf16, inter, shape.swiglu_limit);
        } else {
            post_up_nvfp4_kernel<false><<<post_blocks, 128, 0, stream>>>(
                state.c_out, state.a_factors, factors, state.row_pair, state.row_expert,
                state.total_pad_rows, out_bf16, inter, shape.swiglu_limit);
        }
    } else {
        post_down_nvfp4_kernel<<<post_blocks, 256, 0, stream>>>(
            state.c_out, state.a_factors, factors, state.row_pair, state.row_expert,
            work.pair_dst, state.total_pad_rows, out_bf16, hidden);
    }
    CUDA_CHECK(cudaGetLastError());
    t_end(4);
    if (t_on) {
        t_acc[5] += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_wall0)
                        .count();
        if (++t_calls % 40 == 0) {
            const double wall = t_acc[5];
            const double host = wall - t_acc[0] - t_acc[1] - t_acc[2] - t_acc[3] - t_acc[4];
            std::fprintf(stderr,
                         "[qwen4:moe101a %s] calls=40 plan=%.1fms repack=%.1fms gather=%.1fms "
                         "gemm=%.1fms post=%.1fms host/other=%.1fms [prefix=%.1f can=%.1f ws=%.1f "
                         "init_cpu=%.1f run_call=%.1f] wall=%.1fms (avg %.2fms/call)\n",
                         k_is_up ? "up" : "down", t_acc[0], t_acc[1], t_acc[2], t_acc[3],
                         t_acc[4], host, h_acc[0], h_acc[1], h_acc[2], h_acc[3], h_acc[4], wall,
                         wall / 40.0);
            t_acc[0] = t_acc[1] = t_acc[2] = t_acc[3] = t_acc[4] = t_acc[5] = 0.0;
            for (double& v : h_acc) v = 0.0;
        }
    }
}

}  // namespace

bool wgemm_nvfp4_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                           const LaunchPolicy& policy, const Shape& shape) noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("SEPPIA_MOE_NVFP4_101A");
        return !(v != nullptr && v[0] == '0');
    }();
    if (!enabled) return false;
    if (policy.cc != 101) return false;
    if (format != ExpertFormat::nvfp4) return false;
    if (is_up && layout != GateUpLayout::interleaved) return false;
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? (2 * shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % 128) != 0 || (k % 256) != 0) return false;
    return true;
}

void quantize_nvfp4(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, float* out_factors, cudaStream_t stream) {
    nvfp4_101a::launch_quantize_bf16(x_bf16, rows, cols, out_codes, out_scales, out_factors, stream,
                                "moe::quantize_nvfp4: invalid arguments");
}

void wgemm_gate_up_nvfp4(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                         const float* x_factors, int tokens, const RouteWork& work,
                         uint16_t* act_bf16, const LaunchPolicy& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w13_format == ExpertFormat::nvfp4 &&
                     expert.gate_up == GateUpLayout::interleaved &&
                     expert.w13_layout == ExpertLayout::row_major &&
                     expert.w13 != nullptr && expert.w13_scale != nullptr &&
                     expert.w13_factor != nullptr,
                 "moe::wgemm_gate_up_nvfp4: invalid expert");
    run_grouped_nvfp4_101a<true>(expert.w13, expert.w13_scale, expert.w13_factor,
                                 expert.gate_up, expert.w13_layout, x_codes, x_scales, x_factors,
                                 tokens, work, act_bf16, policy, stream);
}

void wgemm_down_nvfp4(const Expert& expert, const uint8_t* act_codes, const uint8_t* act_scales,
                      const float* act_factors, int tokens, const RouteWork& work,
                      uint16_t* down_bf16, const LaunchPolicy& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w2_format == ExpertFormat::nvfp4 &&
                     expert.w2_layout == ExpertLayout::row_major && expert.w2 != nullptr &&
                     expert.w2_scale != nullptr && expert.w2_factor != nullptr,
                 "moe::wgemm_down_nvfp4: invalid expert");
    run_grouped_nvfp4_101a<false>(expert.w2, expert.w2_scale, expert.w2_factor,
                                  GateUpLayout::interleaved, expert.w2_layout, act_codes,
                                  act_scales, act_factors, tokens, work, down_bf16, policy,
                                  stream);
}

}  // namespace seppia::kernels::moe
