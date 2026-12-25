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

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__global__ void fused_adaln_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ hidden_ptr,
    const __nv_bfloat16* __restrict__ shift_ptr,
    const __nv_bfloat16* __restrict__ scale_ptr,
    const float* __restrict__ inv_act_scale_ptr,
    uint8_t* __restrict__ qdata_ptr,
    uint8_t* __restrict__ sf_ptr,
    int rows,
    int dim,
    int k_blocks,
    int k_tiles,
    float eps) {
    // 1 block per row, 1 thread per 16-element NVFP4 micro-block (dim=3072 -> 192 threads = 6 warps).
    const int row = blockIdx.x;
    const int kb = threadIdx.x;
    const int sf_idx = ((row >> 7) * k_tiles + (kb >> 2)) * 512
                     + (row & 31) * 16
                     + ((row & 127) >> 5) * 4
                     + (kb & 3);
    if (row >= rows) {
        if (kb < k_blocks) {
            sf_ptr[sf_idx] = 0u;
        }
        return;
    }

    const int col = kb * 16;
    float x[16];
    float local_sum = 0.0f;
    if (kb < k_blocks) {
        const int4* src = reinterpret_cast<const int4*>(hidden_ptr + static_cast<int64_t>(row) * dim + col);
        const int4 v0 = src[0];
        const int4 v1 = src[1];
        const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = __bfloat162float(b0[i]);
            const float c = __bfloat162float(b1[i]);
            x[i] = a;
            x[8 + i] = c;
            local_sum += a + c;
        }
    }

    __shared__ float s_buf[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
        s_buf[warp] = local_sum;
    }
    __syncthreads();

    __shared__ float s_mean;
    if (warp == 0) {
        float wsum = (lane < num_warps) ? s_buf[lane] : 0.0f;
        wsum = warp_reduce_sum(wsum);
        if (lane == 0) {
            s_mean = wsum / static_cast<float>(dim);
        }
    }
    __syncthreads();

    const float mean = s_mean;
    float local_sq = 0.0f;
    if (kb < k_blocks) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float d = x[i] - mean;
            x[i] = d;
            local_sq += d * d;
        }
    }
    local_sq = warp_reduce_sum(local_sq);
    if (lane == 0) {
        s_buf[warp] = local_sq;
    }
    __syncthreads();

    __shared__ float s_rstd;
    if (warp == 0) {
        float wsq = (lane < num_warps) ? s_buf[lane] : 0.0f;
        wsq = warp_reduce_sum(wsq);
        if (lane == 0) {
            s_rstd = rsqrtf(wsq / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    if (kb >= k_blocks) return;

    const float rstd = s_rstd;
    const int4* sc_src = reinterpret_cast<const int4*>(scale_ptr + col);
    const int4* sh_src = reinterpret_cast<const int4*>(shift_ptr + col);
    const int4 sc0 = sc_src[0];
    const int4 sc1 = sc_src[1];
    const int4 sh0 = sh_src[0];
    const int4 sh1 = sh_src[1];
    const __nv_bfloat16* scb0 = reinterpret_cast<const __nv_bfloat16*>(&sc0);
    const __nv_bfloat16* scb1 = reinterpret_cast<const __nv_bfloat16*>(&sc1);
    const __nv_bfloat16* shb0 = reinterpret_cast<const __nv_bfloat16*>(&sh0);
    const __nv_bfloat16* shb1 = reinterpret_cast<const __nv_bfloat16*>(&sh1);

    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float y0 = x[i] * rstd * (1.0f + __bfloat162float(scb0[i])) + __bfloat162float(shb0[i]);
        const float y1 = x[8 + i] * rstd * (1.0f + __bfloat162float(scb1[i])) + __bfloat162float(shb1[i]);
        x[i] = y0;
        x[8 + i] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
    }

    const float global_scale = *inv_act_scale_ptr;
    const __nv_fp8_e4m3 sf_fp8 = __nv_fp8_e4m3(global_scale * (bmax * (1.0f / 6.0f)));
    sf_ptr[sf_idx] = sf_fp8.__x;

    const float sf_f32 = static_cast<float>(sf_fp8);
    const float qmul = (sf_f32 == 0.0f) ? 0.0f : (global_scale / sf_f32);

    uint8_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 pair;
        pair.x = x[2 * i] * qmul;
        pair.y = x[2 * i + 1] * qmul;
        packed[i] = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest));
    }
    *reinterpret_cast<uint64_t*>(qdata_ptr + static_cast<int64_t>(row) * (k_blocks * 8) + kb * 8) =
        *reinterpret_cast<const uint64_t*>(packed);
}

std::tuple<torch::Tensor, torch::Tensor> fused_adaln_to_nvfp4_cuda(
    torch::Tensor hidden_states,
    torch::Tensor mod_shift,
    torch::Tensor mod_scale,
    torch::Tensor inv_act_scale,
    double eps) {
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.is_contiguous(), "hidden_states must be contiguous CUDA");
    TORCH_CHECK(hidden_states.scalar_type() == torch::kBFloat16, "hidden_states must be bfloat16");
    const int dim = static_cast<int>(hidden_states.size(-1));
    const int rows = static_cast<int>(hidden_states.numel() / dim);
    TORCH_CHECK(dim % 64 == 0 && (dim / 16) <= 1024, "unsupported dim for fused_adaln_to_nvfp4");
    const int k_blocks = dim / 16;
    const int rows_pad = ((rows + 127) / 128) * 128;
    const int k_tiles = (k_blocks + 3) / 4;

    c10::cuda::CUDAGuard guard(hidden_states.device());
    torch::Tensor shift_c = mod_shift.contiguous();
    torch::Tensor scale_c = mod_scale.contiguous();
    torch::Tensor qdata = torch::empty({rows, dim / 2}, hidden_states.options().dtype(torch::kUInt8));
    torch::Tensor block_scales = torch::empty({rows_pad, k_tiles * 4}, hidden_states.options().dtype(torch::kFloat8_e4m3fn));

    const int threads = ((k_blocks + 31) / 32) * 32;
    const auto stream = at::cuda::getCurrentCUDAStream(hidden_states.get_device()).stream();
    fused_adaln_to_nvfp4_kernel<<<rows_pad, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift_c.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(scale_c.data_ptr()),
        inv_act_scale.data_ptr<float>(),
        qdata.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(block_scales.data_ptr()),
        rows,
        dim,
        k_blocks,
        k_tiles,
        static_cast<float>(eps));
    return {block_scales, qdata};
}

std::tuple<torch::Tensor, torch::Tensor> fused_adaln_to_nvfp4_meta(
    torch::Tensor hidden_states,
    torch::Tensor mod_shift,
    torch::Tensor mod_scale,
    torch::Tensor inv_act_scale,
    double eps) {
    const int64_t dim = hidden_states.size(-1);
    const int64_t rows = hidden_states.numel() / dim;
    const int64_t rows_pad = ((rows + 127) / 128) * 128;
    const int64_t k_tiles = ((dim / 16) + 3) / 4;
    return {
        torch::empty({rows_pad, k_tiles * 4}, hidden_states.options().dtype(torch::kFloat8_e4m3fn)),
        torch::empty({rows, dim / 2}, hidden_states.options().dtype(torch::kUInt8)),
    };
}

__global__ void fused_gated_residual_add_kernel(
    const __nv_bfloat16* __restrict__ hidden_ptr,
    const __nv_bfloat16* __restrict__ attn_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int rows,
    int dim_vec) {
    // 1 block per row, vectorized int4 (8 bf16 per thread).
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int64_t row_base = static_cast<int64_t>(row) * dim_vec;
    const int4* h_ptr = reinterpret_cast<const int4*>(hidden_ptr) + row_base;
    const int4* a_ptr = reinterpret_cast<const int4*>(attn_ptr) + row_base;
    const int4* g_ptr = reinterpret_cast<const int4*>(gate_ptr);
    int4* o_ptr = reinterpret_cast<int4*>(out_ptr) + row_base;
    for (int i = threadIdx.x; i < dim_vec; i += blockDim.x) {
        const int4 hv = h_ptr[i];
        const int4 av = a_ptr[i];
        const int4 gv = g_ptr[i];
        int4 ov;
        const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&hv);
        const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
        const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gv);
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ob[j] = __float2bfloat16(__bfloat162float(hb[j]) + __bfloat162float(gb[j]) * __bfloat162float(ab[j]));
        }
        o_ptr[i] = ov;
    }
}

torch::Tensor fused_gated_residual_add_cuda(
    torch::Tensor hidden_states,
    torch::Tensor attn_output,
    torch::Tensor mod_gate) {
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.is_contiguous(), "hidden_states must be contiguous CUDA");
    TORCH_CHECK(attn_output.is_cuda() && attn_output.is_contiguous(), "attn_output must be contiguous CUDA");
    const int dim = static_cast<int>(hidden_states.size(-1));
    const int rows = static_cast<int>(hidden_states.numel() / dim);
    TORCH_CHECK(dim % 8 == 0, "dim must be a multiple of 8");
    c10::cuda::CUDAGuard guard(hidden_states.device());
    torch::Tensor gate_c = mod_gate.contiguous();
    torch::Tensor out = torch::empty_like(hidden_states);
    const int dim_vec = dim / 8;
    const int threads = (dim_vec < 256) ? ((dim_vec + 31) / 32) * 32 : 256;
    const auto stream = at::cuda::getCurrentCUDAStream(hidden_states.get_device()).stream();
    fused_gated_residual_add_kernel<<<rows, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(attn_output.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gate_c.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        rows,
        dim_vec);
    return out;
}

torch::Tensor fused_gated_residual_add_meta(
    torch::Tensor hidden_states,
    torch::Tensor attn_output,
    torch::Tensor mod_gate) {
    return torch::empty_like(hidden_states);
}

__global__ void fused_qwen_swiglu_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate_up_ptr,
    const float* __restrict__ inv_act_scale_ptr,
    uint8_t* __restrict__ qdata_ptr,
    uint8_t* __restrict__ sf_ptr,
    int rows,
    int mlp_hidden,
    int k_blocks,
    int k_tiles) {
    const int kb = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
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
    const int64_t base = static_cast<int64_t>(row) * (2 * mlp_hidden) + col;
    const int4* g_src = reinterpret_cast<const int4*>(gate_up_ptr + base);
    const int4* u_src = reinterpret_cast<const int4*>(gate_up_ptr + base + mlp_hidden);
    const int4 g0 = g_src[0];
    const int4 g1 = g_src[1];
    const int4 u0 = u_src[0];
    const int4 u1 = u_src[1];
    const __nv_bfloat16* gb0 = reinterpret_cast<const __nv_bfloat16*>(&g0);
    const __nv_bfloat16* gb1 = reinterpret_cast<const __nv_bfloat16*>(&g1);
    const __nv_bfloat16* ub0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
    const __nv_bfloat16* ub1 = reinterpret_cast<const __nv_bfloat16*>(&u1);

    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v0 = silu_f32(__bfloat162float(gb0[i])) * __bfloat162float(ub0[i]);
        const float v1 = silu_f32(__bfloat162float(gb1[i])) * __bfloat162float(ub1[i]);
        vals[i] = v0;
        vals[8 + i] = v1;
        bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));
    }

    const float global_scale = *inv_act_scale_ptr;
    const __nv_fp8_e4m3 sf_fp8 = __nv_fp8_e4m3(global_scale * (bmax * (1.0f / 6.0f)));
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

std::tuple<torch::Tensor, torch::Tensor> fused_qwen_swiglu_to_nvfp4_cuda(
    torch::Tensor gate_up,
    torch::Tensor inv_act_scale) {
    TORCH_CHECK(gate_up.is_cuda() && gate_up.is_contiguous(), "gate_up must be contiguous CUDA");
    TORCH_CHECK(gate_up.scalar_type() == torch::kBFloat16, "gate_up must be bfloat16");
    const int full_dim = static_cast<int>(gate_up.size(-1));
    TORCH_CHECK(full_dim % 2 == 0, "gate_up last dim must be even");
    const int mlp_hidden = full_dim / 2;
    TORCH_CHECK(mlp_hidden % 64 == 0, "mlp_hidden must be a multiple of 64");
    const int rows = static_cast<int>(gate_up.numel() / full_dim);
    const int k_blocks = mlp_hidden / 16;
    const int rows_pad = ((rows + 127) / 128) * 128;
    const int k_tiles = (k_blocks + 3) / 4;

    c10::cuda::CUDAGuard guard(gate_up.device());
    torch::Tensor qdata = torch::empty({rows, mlp_hidden / 2}, gate_up.options().dtype(torch::kUInt8));
    torch::Tensor block_scales = torch::empty({rows_pad, k_tiles * 4}, gate_up.options().dtype(torch::kFloat8_e4m3fn));

    const dim3 block(256);
    const dim3 grid((k_blocks + 255) / 256, rows_pad);
    const auto stream = at::cuda::getCurrentCUDAStream(gate_up.get_device()).stream();
    fused_qwen_swiglu_to_nvfp4_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
        inv_act_scale.data_ptr<float>(),
        qdata.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(block_scales.data_ptr()),
        rows,
        mlp_hidden,
        k_blocks,
        k_tiles);
    return {block_scales, qdata};
}

std::tuple<torch::Tensor, torch::Tensor> fused_qwen_swiglu_to_nvfp4_meta(
    torch::Tensor gate_up,
    torch::Tensor inv_act_scale) {
    const int64_t mlp_hidden = gate_up.size(-1) / 2;
    const int64_t rows = gate_up.numel() / gate_up.size(-1);
    const int64_t rows_pad = ((rows + 127) / 128) * 128;
    const int64_t k_tiles = ((mlp_hidden / 16) + 3) / 4;
    return {
        torch::empty({rows_pad, k_tiles * 4}, gate_up.options().dtype(torch::kFloat8_e4m3fn)),
        torch::empty({rows, mlp_hidden / 2}, gate_up.options().dtype(torch::kUInt8)),
    };
}

__global__ void fused_rmsnorm_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ hidden_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    const float* __restrict__ inv_act_scale_ptr,
    uint8_t* __restrict__ qdata_ptr,
    uint8_t* __restrict__ sf_ptr,
    int rows,
    int dim,
    int k_blocks,
    int k_tiles,
    float eps) {
    // 1 block per row, 1 thread per 16-element NVFP4 micro-block (dim=2560 -> 160 threads = 5 warps).
    const int row = blockIdx.x;
    const int kb = threadIdx.x;
    const int sf_idx = ((row >> 7) * k_tiles + (kb >> 2)) * 512
                     + (row & 31) * 16
                     + ((row & 127) >> 5) * 4
                     + (kb & 3);
    if (row >= rows) {
        if (kb < k_blocks) {
            sf_ptr[sf_idx] = 0u;
        }
        return;
    }

    const int col = kb * 16;
    float x[16];
    float local_sq = 0.0f;
    if (kb < k_blocks) {
        const int4* src = reinterpret_cast<const int4*>(hidden_ptr + static_cast<int64_t>(row) * dim + col);
        const int4 v0 = src[0];
        const int4 v1 = src[1];
        const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = __bfloat162float(b0[i]);
            const float c = __bfloat162float(b1[i]);
            x[i] = a;
            x[8 + i] = c;
            local_sq += a * a + c * c;
        }
    }

    __shared__ float s_buf[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    local_sq = warp_reduce_sum(local_sq);
    if (lane == 0) {
        s_buf[warp] = local_sq;
    }
    __syncthreads();

    __shared__ float s_rstd;
    if (warp == 0) {
        float wsq = (lane < num_warps) ? s_buf[lane] : 0.0f;
        wsq = warp_reduce_sum(wsq);
        if (lane == 0) {
            s_rstd = rsqrtf(wsq / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    if (kb >= k_blocks) return;

    const float rstd = s_rstd;
    const int4* w_src = reinterpret_cast<const int4*>(weight_ptr + col);
    const int4 w0 = w_src[0];
    const int4 w1 = w_src[1];
    const __nv_bfloat16* wb0 = reinterpret_cast<const __nv_bfloat16*>(&w0);
    const __nv_bfloat16* wb1 = reinterpret_cast<const __nv_bfloat16*>(&w1);

    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float y0 = x[i] * rstd * __bfloat162float(wb0[i]);
        const float y1 = x[8 + i] * rstd * __bfloat162float(wb1[i]);
        x[i] = y0;
        x[8 + i] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
    }

    const float global_scale = *inv_act_scale_ptr;
    const __nv_fp8_e4m3 sf_fp8 = __nv_fp8_e4m3(global_scale * (bmax * (1.0f / 6.0f)));
    sf_ptr[sf_idx] = sf_fp8.__x;

    const float sf_f32 = static_cast<float>(sf_fp8);
    const float qmul = (sf_f32 == 0.0f) ? 0.0f : (global_scale / sf_f32);

    uint8_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 pair;
        pair.x = x[2 * i] * qmul;
        pair.y = x[2 * i + 1] * qmul;
        packed[i] = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest));
    }
    *reinterpret_cast<uint64_t*>(qdata_ptr + static_cast<int64_t>(row) * (k_blocks * 8) + kb * 8) =
        *reinterpret_cast<const uint64_t*>(packed);
}

std::tuple<torch::Tensor, torch::Tensor> fused_rmsnorm_to_nvfp4_cuda(
    torch::Tensor hidden_states,
    torch::Tensor weight,
    torch::Tensor inv_act_scale,
    double eps) {
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.is_contiguous(), "hidden_states must be contiguous CUDA");
    TORCH_CHECK(hidden_states.scalar_type() == torch::kBFloat16, "hidden_states must be bfloat16");
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.scalar_type() == torch::kBFloat16,
                "weight must be contiguous CUDA bfloat16");
    const int dim = static_cast<int>(hidden_states.size(-1));
    const int rows = static_cast<int>(hidden_states.numel() / dim);
    TORCH_CHECK(dim % 64 == 0 && (dim / 16) <= 1024, "unsupported dim for fused_rmsnorm_to_nvfp4");
    const int k_blocks = dim / 16;
    const int rows_pad = ((rows + 127) / 128) * 128;
    const int k_tiles = (k_blocks + 3) / 4;

    c10::cuda::CUDAGuard guard(hidden_states.device());
    torch::Tensor qdata = torch::empty({rows, dim / 2}, hidden_states.options().dtype(torch::kUInt8));
    torch::Tensor block_scales = torch::empty({rows_pad, k_tiles * 4}, hidden_states.options().dtype(torch::kFloat8_e4m3fn));

    const int threads = ((k_blocks + 31) / 32) * 32;
    const auto stream = at::cuda::getCurrentCUDAStream(hidden_states.get_device()).stream();
    fused_rmsnorm_to_nvfp4_kernel<<<rows_pad, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        inv_act_scale.data_ptr<float>(),
        qdata.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(block_scales.data_ptr()),
        rows,
        dim,
        k_blocks,
        k_tiles,
        static_cast<float>(eps));
    return {block_scales, qdata};
}

std::tuple<torch::Tensor, torch::Tensor> fused_rmsnorm_to_nvfp4_meta(
    torch::Tensor hidden_states,
    torch::Tensor weight,
    torch::Tensor inv_act_scale,
    double eps) {
    const int64_t dim = hidden_states.size(-1);
    const int64_t rows = hidden_states.numel() / dim;
    const int64_t rows_pad = ((rows + 127) / 128) * 128;
    const int64_t k_tiles = ((dim / 16) + 3) / 4;
    return {
        torch::empty({rows_pad, k_tiles * 4}, hidden_states.options().dtype(torch::kFloat8_e4m3fn)),
        torch::empty({rows, dim / 2}, hidden_states.options().dtype(torch::kUInt8)),
    };
}

__global__ void fused_gated_residual_adaln_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ hidden_ptr,
    const __nv_bfloat16* __restrict__ attn_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    const __nv_bfloat16* __restrict__ shift_ptr,
    const __nv_bfloat16* __restrict__ scale_ptr,
    const float* __restrict__ inv_act_scale_ptr,
    __nv_bfloat16* __restrict__ h_new_ptr,
    uint8_t* __restrict__ qdata_ptr,
    uint8_t* __restrict__ sf_ptr,
    int rows,
    int dim,
    int k_blocks,
    int k_tiles,
    float eps) {
    const int row = blockIdx.x;
    const int kb = threadIdx.x;
    const int sf_idx = ((row >> 7) * k_tiles + (kb >> 2)) * 512
                     + (row & 31) * 16
                     + ((row & 127) >> 5) * 4
                     + (kb & 3);
    if (row >= rows) {
        if (kb < k_blocks) {
            sf_ptr[sf_idx] = 0u;
        }
        return;
    }

    const int col = kb * 16;
    float x[16];
    float local_sum = 0.0f;
    if (kb < k_blocks) {
        const int64_t off = static_cast<int64_t>(row) * dim + col;
        const int4* h_src = reinterpret_cast<const int4*>(hidden_ptr + off);
        const int4* a_src = reinterpret_cast<const int4*>(attn_ptr + off);
        const int4* g_src = reinterpret_cast<const int4*>(gate_ptr + col);
        const int4 h0 = h_src[0], h1 = h_src[1];
        const int4 a0 = a_src[0], a1 = a_src[1];
        const int4 g0 = g_src[0], g1 = g_src[1];
        const __nv_bfloat16* hb0 = reinterpret_cast<const __nv_bfloat16*>(&h0);
        const __nv_bfloat16* hb1 = reinterpret_cast<const __nv_bfloat16*>(&h1);
        const __nv_bfloat16* ab0 = reinterpret_cast<const __nv_bfloat16*>(&a0);
        const __nv_bfloat16* ab1 = reinterpret_cast<const __nv_bfloat16*>(&a1);
        const __nv_bfloat16* gb0 = reinterpret_cast<const __nv_bfloat16*>(&g0);
        const __nv_bfloat16* gb1 = reinterpret_cast<const __nv_bfloat16*>(&g1);
        int4 o0, o1;
        __nv_bfloat16* ob0 = reinterpret_cast<__nv_bfloat16*>(&o0);
        __nv_bfloat16* ob1 = reinterpret_cast<__nv_bfloat16*>(&o1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v0 = __bfloat162float(hb0[i]) + __bfloat162float(gb0[i]) * __bfloat162float(ab0[i]);
            const float v1 = __bfloat162float(hb1[i]) + __bfloat162float(gb1[i]) * __bfloat162float(ab1[i]);
            ob0[i] = __float2bfloat16(v0);
            ob1[i] = __float2bfloat16(v1);
            x[i] = v0;
            x[8 + i] = v1;
            local_sum += v0 + v1;
        }
        int4* o_dst = reinterpret_cast<int4*>(h_new_ptr + off);
        o_dst[0] = o0;
        o_dst[1] = o1;
    }

    __shared__ float s_buf[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) s_buf[warp] = local_sum;
    __syncthreads();

    __shared__ float s_mean;
    if (warp == 0) {
        float wsum = (lane < num_warps) ? s_buf[lane] : 0.0f;
        wsum = warp_reduce_sum(wsum);
        if (lane == 0) s_mean = wsum / static_cast<float>(dim);
    }
    __syncthreads();

    const float mean = s_mean;
    float local_sq = 0.0f;
    if (kb < k_blocks) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float d = x[i] - mean;
            x[i] = d;
            local_sq += d * d;
        }
    }
    local_sq = warp_reduce_sum(local_sq);
    if (lane == 0) s_buf[warp] = local_sq;
    __syncthreads();

    __shared__ float s_rstd;
    if (warp == 0) {
        float wsq = (lane < num_warps) ? s_buf[lane] : 0.0f;
        wsq = warp_reduce_sum(wsq);
        if (lane == 0) s_rstd = rsqrtf(wsq / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    if (kb >= k_blocks) return;

    const float rstd = s_rstd;
    const int4* sc_src = reinterpret_cast<const int4*>(scale_ptr + col);
    const int4* sh_src = reinterpret_cast<const int4*>(shift_ptr + col);
    const int4 sc0 = sc_src[0], sc1 = sc_src[1];
    const int4 sh0 = sh_src[0], sh1 = sh_src[1];
    const __nv_bfloat16* scb0 = reinterpret_cast<const __nv_bfloat16*>(&sc0);
    const __nv_bfloat16* scb1 = reinterpret_cast<const __nv_bfloat16*>(&sc1);
    const __nv_bfloat16* shb0 = reinterpret_cast<const __nv_bfloat16*>(&sh0);
    const __nv_bfloat16* shb1 = reinterpret_cast<const __nv_bfloat16*>(&sh1);

    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float y0 = x[i] * rstd * (1.0f + __bfloat162float(scb0[i])) + __bfloat162float(shb0[i]);
        const float y1 = x[8 + i] * rstd * (1.0f + __bfloat162float(scb1[i])) + __bfloat162float(shb1[i]);
        x[i] = y0;
        x[8 + i] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
    }

    const float global_scale = *inv_act_scale_ptr;
    const __nv_fp8_e4m3 sf_fp8 = __nv_fp8_e4m3(global_scale * (bmax * (1.0f / 6.0f)));
    sf_ptr[sf_idx] = sf_fp8.__x;

    const float sf_f32 = static_cast<float>(sf_fp8);
    const float qmul = (sf_f32 == 0.0f) ? 0.0f : (global_scale / sf_f32);

    uint8_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 pair;
        pair.x = x[2 * i] * qmul;
        pair.y = x[2 * i + 1] * qmul;
        packed[i] = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest));
    }
    *reinterpret_cast<uint64_t*>(qdata_ptr + static_cast<int64_t>(row) * (k_blocks * 8) + kb * 8) =
        *reinterpret_cast<const uint64_t*>(packed);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_gated_residual_adaln_to_nvfp4_cuda(
    torch::Tensor hidden_states,
    torch::Tensor attn_output,
    torch::Tensor mod_gate,
    torch::Tensor next_shift,
    torch::Tensor next_scale,
    torch::Tensor next_inv_act_scale,
    double next_eps) {
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.is_contiguous(), "hidden_states must be contiguous CUDA");
    TORCH_CHECK(attn_output.is_cuda() && attn_output.is_contiguous(), "attn_output must be contiguous CUDA");
    const int dim = static_cast<int>(hidden_states.size(-1));
    const int rows = static_cast<int>(hidden_states.numel() / dim);
    TORCH_CHECK(dim % 64 == 0 && (dim / 16) <= 1024, "unsupported dim for fused_gated_residual_adaln_to_nvfp4");
    const int k_blocks = dim / 16;
    const int rows_pad = ((rows + 127) / 128) * 128;
    const int k_tiles = (k_blocks + 3) / 4;

    c10::cuda::CUDAGuard guard(hidden_states.device());
    torch::Tensor gate_c = mod_gate.contiguous();
    torch::Tensor shift_c = next_shift.contiguous();
    torch::Tensor scale_c = next_scale.contiguous();
    torch::Tensor h_new = torch::empty_like(hidden_states);
    torch::Tensor qdata = torch::empty({rows, dim / 2}, hidden_states.options().dtype(torch::kUInt8));
    torch::Tensor block_scales = torch::empty({rows_pad, k_tiles * 4}, hidden_states.options().dtype(torch::kFloat8_e4m3fn));

    const int threads = ((k_blocks + 31) / 32) * 32;
    const auto stream = at::cuda::getCurrentCUDAStream(hidden_states.get_device()).stream();
    fused_gated_residual_adaln_to_nvfp4_kernel<<<rows_pad, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(attn_output.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gate_c.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift_c.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(scale_c.data_ptr()),
        next_inv_act_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(h_new.data_ptr()),
        qdata.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(block_scales.data_ptr()),
        rows,
        dim,
        k_blocks,
        k_tiles,
        static_cast<float>(next_eps));
    return {h_new, block_scales, qdata};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_gated_residual_adaln_to_nvfp4_meta(
    torch::Tensor hidden_states,
    torch::Tensor attn_output,
    torch::Tensor mod_gate,
    torch::Tensor next_shift,
    torch::Tensor next_scale,
    torch::Tensor next_inv_act_scale,
    double next_eps) {
    const int64_t dim = hidden_states.size(-1);
    const int64_t rows = hidden_states.numel() / dim;
    const int64_t rows_pad = ((rows + 127) / 128) * 128;
    const int64_t k_tiles = ((dim / 16) + 3) / 4;
    return {
        torch::empty_like(hidden_states),
        torch::empty({rows_pad, k_tiles * 4}, hidden_states.options().dtype(torch::kFloat8_e4m3fn)),
        torch::empty({rows, dim / 2}, hidden_states.options().dtype(torch::kUInt8)),
    };
}

}  // namespace

TORCH_LIBRARY(klein_fast, m) {
    m.def("nvfp4_amax_scales(Tensor input_2d, Tensor weight_scale) -> (Tensor, Tensor)");
    m.def("nvfp4_amax_act_scale(Tensor input_2d) -> (Tensor, Tensor)");
    m.def("fused_attention_swiglu_to_nvfp4(Tensor attention_output, Tensor projected, Tensor inv_act_scale, int hidden_size, int mlp_hidden_size) -> (Tensor, Tensor)");
    m.def("fused_adaln_to_nvfp4(Tensor hidden_states, Tensor mod_shift, Tensor mod_scale, Tensor inv_act_scale, float eps) -> (Tensor, Tensor)");
    m.def("fused_gated_residual_add(Tensor hidden_states, Tensor attn_output, Tensor mod_gate) -> Tensor");
    m.def("fused_qwen_swiglu_to_nvfp4(Tensor gate_up, Tensor inv_act_scale) -> (Tensor, Tensor)");
    m.def("fused_rmsnorm_to_nvfp4(Tensor hidden_states, Tensor weight, Tensor inv_act_scale, float eps) -> (Tensor, Tensor)");
    m.def("fused_gated_residual_adaln_to_nvfp4(Tensor hidden_states, Tensor attn_output, Tensor mod_gate, Tensor next_shift, Tensor next_scale, Tensor next_inv_act_scale, float next_eps) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(klein_fast, CUDA, m) {
    m.impl("nvfp4_amax_scales", &nvfp4_amax_scales_cuda);
    m.impl("nvfp4_amax_act_scale", &nvfp4_amax_act_scale_cuda);
    m.impl("fused_attention_swiglu_to_nvfp4", &fused_attention_swiglu_to_nvfp4_cuda);
    m.impl("fused_adaln_to_nvfp4", &fused_adaln_to_nvfp4_cuda);
    m.impl("fused_gated_residual_add", &fused_gated_residual_add_cuda);
    m.impl("fused_qwen_swiglu_to_nvfp4", &fused_qwen_swiglu_to_nvfp4_cuda);
    m.impl("fused_rmsnorm_to_nvfp4", &fused_rmsnorm_to_nvfp4_cuda);
    m.impl("fused_gated_residual_adaln_to_nvfp4", &fused_gated_residual_adaln_to_nvfp4_cuda);
}

TORCH_LIBRARY_IMPL(klein_fast, Meta, m) {
    m.impl("nvfp4_amax_scales", &nvfp4_amax_scales_meta);
    m.impl("nvfp4_amax_act_scale", &nvfp4_amax_act_scale_meta);
    m.impl("fused_attention_swiglu_to_nvfp4", &fused_attention_swiglu_to_nvfp4_meta);
    m.impl("fused_adaln_to_nvfp4", &fused_adaln_to_nvfp4_meta);
    m.impl("fused_gated_residual_add", &fused_gated_residual_add_meta);
    m.impl("fused_qwen_swiglu_to_nvfp4", &fused_qwen_swiglu_to_nvfp4_meta);
    m.impl("fused_rmsnorm_to_nvfp4", &fused_rmsnorm_to_nvfp4_meta);
    m.impl("fused_gated_residual_adaln_to_nvfp4", &fused_gated_residual_adaln_to_nvfp4_meta);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
