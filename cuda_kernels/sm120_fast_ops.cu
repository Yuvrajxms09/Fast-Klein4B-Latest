#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <tuple>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxBlocks = 256;

__device__ float g_block_max[kMaxBlocks];
__device__ unsigned int g_block_counter = 0u;

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        val = (lane < kWarps) ? smem[lane] : 0.0f;
        val = warp_reduce_max(val);
    }
    return val;
}

template <bool kComputeOutputScale>
__global__ void bf16_amax_scales_kernel(
    const void* __restrict__ input_ptr,
    int64_t n_vec,
    const float* __restrict__ weight_scale_ptr,
    float* __restrict__ out0_ptr,
    float* __restrict__ out1_ptr) {
    const int4* vec_ptr = reinterpret_cast<const int4*>(input_ptr);
    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec;
         i += stride) {
        const int4 v = vec_ptr[i];
        uint32_t u0 = static_cast<uint32_t>(v.x) & 0x7FFF7FFFu;
        uint32_t u1 = static_cast<uint32_t>(v.y) & 0x7FFF7FFFu;
        uint32_t u2 = static_cast<uint32_t>(v.z) & 0x7FFF7FFFu;
        uint32_t u3 = static_cast<uint32_t>(v.w) & 0x7FFF7FFFu;
        __nv_bfloat162 b0 = __hmax2(
            *reinterpret_cast<const __nv_bfloat162*>(&m0),
            *reinterpret_cast<const __nv_bfloat162*>(&u0));
        __nv_bfloat162 b1 = __hmax2(
            *reinterpret_cast<const __nv_bfloat162*>(&m1),
            *reinterpret_cast<const __nv_bfloat162*>(&u1));
        __nv_bfloat162 b2 = __hmax2(
            *reinterpret_cast<const __nv_bfloat162*>(&m2),
            *reinterpret_cast<const __nv_bfloat162*>(&u2));
        __nv_bfloat162 b3 = __hmax2(
            *reinterpret_cast<const __nv_bfloat162*>(&m3),
            *reinterpret_cast<const __nv_bfloat162*>(&u3));
        m0 = *reinterpret_cast<const uint32_t*>(&b0);
        m1 = *reinterpret_cast<const uint32_t*>(&b1);
        m2 = *reinterpret_cast<const uint32_t*>(&b2);
        m3 = *reinterpret_cast<const uint32_t*>(&b3);
    }

    __nv_bfloat162 bm01 = __hmax2(
        *reinterpret_cast<const __nv_bfloat162*>(&m0),
        *reinterpret_cast<const __nv_bfloat162*>(&m1));
    __nv_bfloat162 bm23 = __hmax2(
        *reinterpret_cast<const __nv_bfloat162*>(&m2),
        *reinterpret_cast<const __nv_bfloat162*>(&m3));
    __nv_bfloat162 bm = __hmax2(bm01, bm23);
    float val = fmaxf(__bfloat162float(bm.x), __bfloat162float(bm.y));

    __shared__ float smem[kWarps];
    float block_max = block_reduce_max(val, smem);

    if (gridDim.x == 1) {
        if (threadIdx.x == 0) {
            const float act_scale = block_max * (1.0f / 2688.0f);
            if constexpr (kComputeOutputScale) {
                *out0_ptr = 1.0f / act_scale;
                *out1_ptr = act_scale * (*weight_scale_ptr);
            } else {
                *out0_ptr = act_scale;
                *out1_ptr = 1.0f / act_scale;
            }
        }
        return;
    }

    __shared__ bool is_last;
    if (threadIdx.x == 0) {
        g_block_max[blockIdx.x] = block_max;
        __threadfence();
        const unsigned int ticket = atomicAdd(&g_block_counter, 1u);
        is_last = (ticket == static_cast<unsigned int>(gridDim.x - 1));
    }
    __syncthreads();

    if (is_last) {
        float v = (threadIdx.x < gridDim.x) ? g_block_max[threadIdx.x] : 0.0f;
        float global_max = block_reduce_max(v, smem);
        if (threadIdx.x == 0) {
            const float act_scale = global_max * (1.0f / 2688.0f);
            if constexpr (kComputeOutputScale) {
                *out0_ptr = 1.0f / act_scale;
                *out1_ptr = act_scale * (*weight_scale_ptr);
            } else {
                *out0_ptr = act_scale;
                *out1_ptr = 1.0f / act_scale;
            }
            g_block_counter = 0u;
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor> nvfp4_amax_scales_cuda(
    torch::Tensor input_2d,
    torch::Tensor weight_scale) {
    TORCH_CHECK(input_2d.is_cuda() && input_2d.is_contiguous(), "input_2d must be contiguous CUDA");
    TORCH_CHECK(input_2d.scalar_type() == torch::kBFloat16, "input_2d must be bfloat16");
    TORCH_CHECK(weight_scale.is_cuda() && weight_scale.scalar_type() == torch::kFloat32,
                "weight_scale must be CUDA float32");
    const int64_t numel = input_2d.numel();
    TORCH_CHECK(numel > 0 && (numel % 8 == 0), "input_2d numel must be a positive multiple of 8");

    c10::cuda::CUDAGuard guard(input_2d.device());
    auto opts = weight_scale.options().dtype(torch::kFloat32);
    torch::Tensor inv_act_scale = torch::empty({}, opts);
    torch::Tensor output_scale = torch::empty({}, opts);

    const int64_t n_vec = numel / 8;
    int grid = static_cast<int>((n_vec + kThreads * 4 - 1) / (kThreads * 4));
    if (grid < 1) grid = 1;
    if (grid > kMaxBlocks) grid = kMaxBlocks;

    const auto stream = at::cuda::getCurrentCUDAStream(input_2d.get_device()).stream();
    bf16_amax_scales_kernel<true><<<grid, kThreads, 0, stream>>>(
        input_2d.data_ptr(),
        n_vec,
        weight_scale.data_ptr<float>(),
        inv_act_scale.data_ptr<float>(),
        output_scale.data_ptr<float>());
    return {inv_act_scale, output_scale};
}

std::tuple<torch::Tensor, torch::Tensor> nvfp4_amax_scales_meta(
    torch::Tensor input_2d,
    torch::Tensor weight_scale) {
    auto opts = weight_scale.options().dtype(torch::kFloat32);
    return {torch::empty({}, opts), torch::empty({}, opts)};
}

std::tuple<torch::Tensor, torch::Tensor> nvfp4_amax_act_scale_cuda(
    torch::Tensor input_2d) {
    TORCH_CHECK(input_2d.is_cuda() && input_2d.is_contiguous(), "input_2d must be contiguous CUDA");
    TORCH_CHECK(input_2d.scalar_type() == torch::kBFloat16, "input_2d must be bfloat16");
    const int64_t numel = input_2d.numel();
    TORCH_CHECK(numel > 0 && (numel % 8 == 0), "input_2d numel must be a positive multiple of 8");

    c10::cuda::CUDAGuard guard(input_2d.device());
    auto opts = input_2d.options().dtype(torch::kFloat32);
    torch::Tensor act_scale = torch::empty({}, opts);
    torch::Tensor inv_act_scale = torch::empty({}, opts);

    const int64_t n_vec = numel / 8;
    int grid = static_cast<int>((n_vec + kThreads * 4 - 1) / (kThreads * 4));
    if (grid < 1) grid = 1;
    if (grid > kMaxBlocks) grid = kMaxBlocks;

    const auto stream = at::cuda::getCurrentCUDAStream(input_2d.get_device()).stream();
    bf16_amax_scales_kernel<false><<<grid, kThreads, 0, stream>>>(
        input_2d.data_ptr(),
        n_vec,
        nullptr,
        act_scale.data_ptr<float>(),
        inv_act_scale.data_ptr<float>());
    return {act_scale, inv_act_scale};
}

std::tuple<torch::Tensor, torch::Tensor> nvfp4_amax_act_scale_meta(
    torch::Tensor input_2d) {
    auto opts = input_2d.options().dtype(torch::kFloat32);
    return {torch::empty({}, opts), torch::empty({}, opts)};
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__global__ void fused_attention_swiglu_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ attn_ptr,
    const __nv_bfloat16* __restrict__ proj_ptr,
    const float* __restrict__ inv_act_scale_ptr,
    uint8_t* __restrict__ qdata_ptr,
    uint8_t* __restrict__ sf_ptr,
    int rows,
    int rows_pad,
    int hidden_size,
    int mlp_hidden_size,
    int proj_stride,
    int k_blocks,
    int k_tiles) {
    // Each thread processes one 16-element micro-block (row, kb).
    // Grid: (k_blocks / 16, rows_pad) or (cdiv(k_blocks, 256), rows_pad)
    const int row = blockIdx.y;
    const int kb = blockIdx.x * blockDim.x + threadIdx.x;
    if (kb >= k_blocks) return;

    const int sf_idx = ((row >> 7) * k_tiles + (kb >> 2)) * 512
                     + (row & 31) * 16
                     + ((row & 127) >> 5) * 4
                     + (kb & 3);

    if (row >= rows) {
        sf_ptr[sf_idx] = 0u;
        return;
    }

    const int col = kb * 16;
    float vals[16];
    if (col < hidden_size) {
        const int4* src = reinterpret_cast<const int4*>(attn_ptr + static_cast<int64_t>(row) * hidden_size + col);
        const int4 v0 = src[0];
        const int4 v1 = src[1];
        const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = __bfloat162float(b0[i]);
            vals[8 + i] = __bfloat162float(b1[i]);
        }
    } else {
        const int mlp_col = col - hidden_size;
        const int64_t mlp_base = static_cast<int64_t>(row) * proj_stride + 3 * hidden_size + mlp_col;
        const int4* g_src = reinterpret_cast<const int4*>(proj_ptr + mlp_base);
        const int4* v_src = reinterpret_cast<const int4*>(proj_ptr + mlp_base + mlp_hidden_size);
        const int4 g0 = g_src[0];
        const int4 g1 = g_src[1];
        const int4 u0 = v_src[0];
        const int4 u1 = v_src[1];
        const __nv_bfloat16* gb0 = reinterpret_cast<const __nv_bfloat16*>(&g0);
        const __nv_bfloat16* gb1 = reinterpret_cast<const __nv_bfloat16*>(&g1);
        const __nv_bfloat16* ub0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
        const __nv_bfloat16* ub1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = silu_f32(__bfloat162float(gb0[i])) * __bfloat162float(ub0[i]);
            vals[8 + i] = silu_f32(__bfloat162float(gb1[i])) * __bfloat162float(ub1[i]);
        }
    }

    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        bmax = fmaxf(bmax, fabsf(vals[i]));
    }
    const float global_scale = *inv_act_scale_ptr;
    const float raw_scale = global_scale * (bmax * (1.0f / 6.0f));
    const __nv_fp8_e4m3 sf_fp8 = __nv_fp8_e4m3(raw_scale);
    sf_ptr[sf_idx] = sf_fp8.__x;

    const float sf_f32 = static_cast<float>(sf_fp8);
    const float qmul = (sf_f32 == 0.0f) ? 0.0f : (global_scale / sf_f32);

    uint8_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 pair;
        pair.x = vals[2 * i] * qmul;
        pair.y = vals[2 * i + 1] * qmul;
        packed[i] = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest));
    }
    *reinterpret_cast<uint64_t*>(qdata_ptr + static_cast<int64_t>(row) * (k_blocks * 8) + kb * 8) =
        *reinterpret_cast<const uint64_t*>(packed);
}

std::tuple<torch::Tensor, torch::Tensor> fused_attention_swiglu_to_nvfp4_cuda(
    torch::Tensor attention_output,
    torch::Tensor projected,
    torch::Tensor inv_act_scale,
    int64_t hidden_size,
    int64_t mlp_hidden_size) {
    TORCH_CHECK(attention_output.is_cuda() && attention_output.is_contiguous(), "attention_output must be contiguous CUDA");
    TORCH_CHECK(projected.is_cuda() && projected.is_contiguous(), "projected must be contiguous CUDA");
    TORCH_CHECK(attention_output.scalar_type() == torch::kBFloat16 && projected.scalar_type() == torch::kBFloat16,
                "inputs must be bfloat16");
    const int rows = static_cast<int>(projected.size(0) * projected.size(1));
    const int k = static_cast<int>(hidden_size + mlp_hidden_size);
    TORCH_CHECK((hidden_size % 16 == 0) && (mlp_hidden_size % 16 == 0) && (k % 64 == 0),
                "dimensions must be multiples of 16/64");
    const int k_blocks = k / 16;
    const int rows_pad = ((rows + 127) / 128) * 128;
    const int k_tiles = (k_blocks + 3) / 4;

    c10::cuda::CUDAGuard guard(projected.device());
    auto u8_opts = projected.options().dtype(torch::kUInt8);
    auto fp8_opts = projected.options().dtype(torch::kFloat8_e4m3fn);
    torch::Tensor qdata = torch::empty({rows, k / 2}, u8_opts);
    torch::Tensor block_scales = torch::empty({rows_pad, k_tiles * 4}, fp8_opts);

    const dim3 block(256);
    const dim3 grid((k_blocks + 255) / 256, rows_pad);
    const auto stream = at::cuda::getCurrentCUDAStream(projected.get_device()).stream();
    fused_attention_swiglu_to_nvfp4_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attention_output.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(projected.data_ptr()),
        inv_act_scale.data_ptr<float>(),
        qdata.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(block_scales.data_ptr()),
        rows,
        rows_pad,
        static_cast<int>(hidden_size),
        static_cast<int>(mlp_hidden_size),
        static_cast<int>(projected.stride(1)),
        k_blocks,
        k_tiles);
    return {block_scales, qdata};
}

std::tuple<torch::Tensor, torch::Tensor> fused_attention_swiglu_to_nvfp4_meta(
    torch::Tensor attention_output,
    torch::Tensor projected,
    torch::Tensor inv_act_scale,
    int64_t hidden_size,
    int64_t mlp_hidden_size) {
    const int64_t rows = projected.size(0) * projected.size(1);
    const int64_t k = hidden_size + mlp_hidden_size;
    const int64_t rows_pad = ((rows + 127) / 128) * 128;
    const int64_t k_tiles = ((k / 16) + 3) / 4;
    return {
        torch::empty({rows_pad, k_tiles * 4}, projected.options().dtype(torch::kFloat8_e4m3fn)),
        torch::empty({rows, k / 2}, projected.options().dtype(torch::kUInt8)),
    };
}

}  // namespace

TORCH_LIBRARY(klein_fast, m) {
    m.def("nvfp4_amax_scales(Tensor input_2d, Tensor weight_scale) -> (Tensor, Tensor)");
    m.def("nvfp4_amax_act_scale(Tensor input_2d) -> (Tensor, Tensor)");
    m.def("fused_attention_swiglu_to_nvfp4(Tensor attention_output, Tensor projected, Tensor inv_act_scale, int hidden_size, int mlp_hidden_size) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(klein_fast, CUDA, m) {
    m.impl("nvfp4_amax_scales", &nvfp4_amax_scales_cuda);
    m.impl("nvfp4_amax_act_scale", &nvfp4_amax_act_scale_cuda);
    m.impl("fused_attention_swiglu_to_nvfp4", &fused_attention_swiglu_to_nvfp4_cuda);
}

TORCH_LIBRARY_IMPL(klein_fast, Meta, m) {
    m.impl("nvfp4_amax_scales", &nvfp4_amax_scales_meta);
    m.impl("nvfp4_amax_act_scale", &nvfp4_amax_act_scale_meta);
    m.impl("fused_attention_swiglu_to_nvfp4", &fused_attention_swiglu_to_nvfp4_meta);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
