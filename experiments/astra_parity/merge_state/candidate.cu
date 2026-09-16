// Candidate for the Astra-parity task `merge_state` (SGLang kernel name in
// the Astra paper: merge_attn_states_lse).
//
// Clean-room implementation of the optimization PUBLISHED by Astra
// (arXiv:2509.07506v2, Section 5.3 / Figure 2; repo layout of
// Anjiang-Wei/Astra test/merge/): one thread block per (seq, head) state
// vector, with the LSE mixing weights hoisted out of the element loop so
// the inner loop keeps only loads, one fmaf, and a store; vectorized
// float4 / __half2 access where head_dim allows; __fdividef fast math.
// Not a verbatim copy of Astra's source (repo rule: short factual
// citations only) — technique-level re-implementation.
//
// Semantics follow the STOCK kernel of our pinned image (sgl-kernel
// 0.4.6.post1 merge_state_v2, kernels/aot/csrc/attention/
// merge_attn_states.cu), which uses the NATURAL-LOG LSE convention:
// weights ~ exp(s - smax), s_out = logf(denom) + smax. (Stage-3
// diagnosis 2026-09-15: Astra's extracted merge_v1/ultimate pair used a
// base-2 exp2f/log2f convention; matching the stock reference instead so
// the correctness gate compares the same operator.) v_* are [seq_len,
// num_heads, head_dim] value tensors, s_* are [seq_len, num_heads] fp32
// log-sum-exp scores; out = (wa*va + wb*vb) / (wa + wb).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float from_f(float, float x) { return x; }
__device__ __forceinline__ __half from_f(__half, float x) { return __float2half(x); }
__device__ __forceinline__ __nv_bfloat16 from_f(__nv_bfloat16, float x) {
  return __float2bfloat16(x);
}

template <typename T>
__global__ void merge_state_kernel(const T* __restrict__ v_a,
                                   const float* __restrict__ s_a,
                                   const T* __restrict__ v_b,
                                   const float* __restrict__ s_b,
                                   T* __restrict__ v_out,
                                   float* __restrict__ s_out,
                                   uint32_t num_heads, uint32_t head_dim) {
  // One block per (seq, head) vector: blockIdx.y = seq, blockIdx.z = head.
  const uint32_t sh = blockIdx.y * num_heads + blockIdx.z;

  // ---- loop-invariant mixing weights, hoisted per Astra Fig. 2 ----
  const float sa = s_a[sh];
  const float sb = s_b[sh];
  const float smax = fmaxf(sa, sb);
  const float wa_e = expf(sa - smax);
  const float wb_e = expf(sb - smax);
  const float denom = wa_e + wb_e + 1e-12f;
  const float inv_den = __fdividef(1.0f, denom);
  const float wa = wa_e * inv_den;
  const float wb = wb_e * inv_den;
  if (threadIdx.x == 0) {
    s_out[sh] = __logf(denom) + smax;  // thread 0 writes the merged LSE
  }

  const uint64_t base = static_cast<uint64_t>(sh) * head_dim;

  if constexpr (std::is_same_v<T, float>) {
    if ((head_dim & 3u) == 0u) {  // float4 path, no tail by construction
      const uint32_t n4 = head_dim >> 2;
      const float4* a4 = reinterpret_cast<const float4*>(v_a + base);
      const float4* b4 = reinterpret_cast<const float4*>(v_b + base);
      float4* o4 = reinterpret_cast<float4*>(v_out + base);
#pragma unroll 4
      for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 a = a4[i];
        const float4 b = b4[i];
        float4 r;
        r.x = fmaf(wa, a.x, wb * b.x);
        r.y = fmaf(wa, a.y, wb * b.y);
        r.z = fmaf(wa, a.z, wb * b.z);
        r.w = fmaf(wa, a.w, wb * b.w);
        o4[i] = r;
      }
      return;
    }
  } else if constexpr (std::is_same_v<T, __half>) {
    if ((head_dim & 1u) == 0u) {  // __half2 path, no tail by construction
      const uint32_t n2 = head_dim >> 1;
      const __half2* a2 = reinterpret_cast<const __half2*>(v_a + base);
      const __half2* b2 = reinterpret_cast<const __half2*>(v_b + base);
      __half2* o2 = reinterpret_cast<__half2*>(v_out + base);
#pragma unroll 2
      for (uint32_t i = threadIdx.x; i < n2; i += blockDim.x) {
        const float2 av = __half22float2(a2[i]);
        const float2 bv = __half22float2(b2[i]);
        o2[i] = __floats2half2_rn(fmaf(wa, av.x, wb * bv.x),
                                  fmaf(wa, av.y, wb * bv.y));
      }
      return;
    }
  }
  // Scalar fallback: bf16, odd head_dim, float head_dim not %4.
  for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float va = to_f(v_a[base + d]);
    const float vb = to_f(v_b[base + d]);
    v_out[base + d] = from_f(T{}, fmaf(wa, va, wb * vb));
  }
}

inline uint32_t round_up_32(uint32_t d) { return (d + 31u) & ~31u; }

bool check_input(const torch::Tensor& t) {
  return t.is_cuda() && t.is_contiguous() && t.scalar_type() != torch::kBool;
}

}  // namespace

void merge_state(torch::Tensor v_a, torch::Tensor s_a, torch::Tensor v_b,
                 torch::Tensor s_b, torch::Tensor v_out, torch::Tensor s_out) {
  TORCH_CHECK(check_input(v_a) && check_input(s_a) && check_input(v_b) &&
                  check_input(s_b) && check_input(v_out) && check_input(s_out),
              "all tensors must be contiguous CUDA tensors");
  TORCH_CHECK(v_a.dim() == 3 && s_a.dim() == 2, "v_* must be 3-D, s_* 2-D");
  TORCH_CHECK(s_a.scalar_type() == torch::kFloat32 && s_a.sizes() == s_b.sizes() &&
                  s_a.sizes() == s_out.sizes(),
              "score tensors must be fp32 [seq_len, num_heads]");
  TORCH_CHECK(v_a.sizes() == v_b.sizes() && v_a.sizes() == v_out.sizes(),
              "value tensor shapes must match");
  const int64_t seq_len = v_a.size(0);
  const int64_t num_heads = v_a.size(1);
  const int64_t head_dim = v_a.size(2);
  TORCH_CHECK(v_a.device() == s_a.device() && v_a.device() == v_out.device(),
              "all tensors must share one device");
  TORCH_CHECK(s_a.size(0) == seq_len && s_a.size(1) == num_heads,
              "score shape must be [seq_len, num_heads]");

  const uint32_t threads =
      head_dim < 32 ? 32 : std::min<uint32_t>(1024u, round_up_32((uint32_t)head_dim));
  const dim3 grid(1, (uint32_t)seq_len, (uint32_t)num_heads);
  const dim3 block(threads);
  auto stream = at::cuda::getCurrentCUDAStream();

#define LAUNCH_MERGE(T)                                                   \
  merge_state_kernel<T><<<grid, block, 0, stream>>>(                      \
      reinterpret_cast<const T*>(v_a.data_ptr()), s_a.data_ptr<float>(),  \
      reinterpret_cast<const T*>(v_b.data_ptr()), s_b.data_ptr<float>(),  \
      reinterpret_cast<T*>(v_out.data_ptr()), s_out.data_ptr<float>(),    \
      (uint32_t)num_heads, (uint32_t)head_dim)
  switch (v_a.scalar_type()) {
    case torch::kFloat32:
      LAUNCH_MERGE(float);
      break;
    case torch::kFloat16:
      LAUNCH_MERGE(__half);
      break;
    case torch::kBFloat16:
      LAUNCH_MERGE(__nv_bfloat16);
      break;
    default:
      TORCH_CHECK(false, "merge_state candidate: unsupported value dtype");
  }
#undef LAUNCH_MERGE
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "merge_state candidate launch failed: ",
              cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("merge_state", &merge_state,
        "Astra-parity candidate: merge_state (LSE merge, hoisted weights + "
        "vectorized access)");
}
