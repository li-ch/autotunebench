// Candidate for the Astra-parity task `silu_and_mul`.
//
// Clean-room implementation of the optimization PUBLISHED by Astra
// (arXiv:2509.07506v2, Section 5.3 / Figures 4-5; repo layout of
// Anjiang-Wei/Astra test/silu/): (a) vectorized memory access — pairs of
// contiguous half values loaded as __half2 (float4 for the fp32 path)
// instead of scalar loads; (b) fast-math SiLU — x*sigmoid(x) computed
// with __expf / __frcp_rn / __fmul_rn instead of expf + division; one
// block-row per batch element with grid.y = B and __launch_bounds__ to
// request 4 blocks/SM. Not a verbatim copy of Astra's source (repo rule:
// short factual citations only) — technique-level re-implementation.
//
// Semantics match SGLang's silu_and_mul: input [B, 2D] where x is the
// first D columns and gate the last D; out[B, D] = silu(x) * gate.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr int BLOCK_SIZE = 256;

__device__ __forceinline__ float silu_fast(float x) {
  // x * sigmoid(x) via fast math (Astra Fig. 5).
  const float y = __expf(-x);
  const float r = __frcp_rn(1.0f + y);
  return __fmul_rn(x, r);
}

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float from_f(float, float x) { return x; }
__device__ __forceinline__ __half from_f(__half, float x) { return __float2half(x); }
__device__ __forceinline__ __nv_bfloat16 from_f(__nv_bfloat16, float x) {
  return __float2bfloat16(x);
}

// fp32 kernel: float4 vectorized (Astra Fig. 4 pattern, W = 4).
__global__ __launch_bounds__(BLOCK_SIZE, 4) void silu_and_mul_float_kernel(
    const float* __restrict__ input, float* __restrict__ output, int32_t D) {
  const int64_t row = blockIdx.y;
  const float* row_in = input + row * (int64_t)(2) * D;
  const float* x_ptr = row_in;
  const float* g_ptr = row_in + D;
  float* row_out = output + row * (int64_t)D;

  if ((D & 3) == 0) {
    const int n4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x_ptr);
    const float4* g4 = reinterpret_cast<const float4*>(g_ptr);
    float4* o4 = reinterpret_cast<float4*>(row_out);
#pragma unroll 4
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4;
         i += gridDim.x * blockDim.x) {
      const float4 x = x4[i];
      const float4 g = g4[i];
      float4 o;
      o.x = silu_fast(x.x) * g.x;
      o.y = silu_fast(x.y) * g.y;
      o.z = silu_fast(x.z) * g.z;
      o.w = silu_fast(x.w) * g.w;
      o4[i] = o;
    }
  } else {
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D;
         d += gridDim.x * blockDim.x) {
      row_out[d] = silu_fast(x_ptr[d]) * g_ptr[d];
    }
  }
}

// fp16 kernel: __half2 vectorized (Astra Fig. 4, W = 2).
__global__ __launch_bounds__(BLOCK_SIZE, 4) void silu_and_mul_half_kernel(
    const __half* __restrict__ input, __half* __restrict__ output, int32_t D) {
  const int64_t row = blockIdx.y;
  const __half* row_in = input + row * (int64_t)(2) * D;
  const __half* x_ptr = row_in;
  const __half* g_ptr = row_in + D;
  __half* row_out = output + row * (int64_t)D;

  if ((D & 1) == 0) {
    const int n2 = D >> 1;
    const __half2* x2 = reinterpret_cast<const __half2*>(x_ptr);
    const __half2* g2 = reinterpret_cast<const __half2*>(g_ptr);
    __half2* o2 = reinterpret_cast<__half2*>(row_out);
#pragma unroll 2
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n2;
         i += gridDim.x * blockDim.x) {
      const float2 xv = __half22float2(x2[i]);
      const float2 gv = __half22float2(g2[i]);
      float2 ov;
      ov.x = silu_fast(xv.x) * gv.x;
      ov.y = silu_fast(xv.y) * gv.y;
      o2[i] = __float22half2_rn(ov);
    }
  } else {
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D;
         d += gridDim.x * blockDim.x) {
      row_out[d] = from_f(__half{}, silu_fast(to_f(x_ptr[d])) * to_f(g_ptr[d]));
    }
  }
}

// bf16 kernel: scalar (matches Astra's repo, which left bf16 scalar).
__global__ __launch_bounds__(BLOCK_SIZE, 4) void silu_and_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ input, __nv_bfloat16* __restrict__ output,
    int32_t D) {
  const int64_t row = blockIdx.y;
  const __nv_bfloat16* row_in = input + row * (int64_t)(2) * D;
  const __nv_bfloat16* x_ptr = row_in;
  const __nv_bfloat16* g_ptr = row_in + D;
  __nv_bfloat16* row_out = output + row * (int64_t)D;
  for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D;
       d += gridDim.x * blockDim.x) {
    row_out[d] =
        from_f(__nv_bfloat16{}, silu_fast(to_f(x_ptr[d])) * to_f(g_ptr[d]));
  }
}

bool check_input(const torch::Tensor& t) {
  return t.is_cuda() && t.is_contiguous();
}

}  // namespace

void sgl_silu_and_mul(torch::Tensor input, torch::Tensor output) {
  TORCH_CHECK(check_input(input) && check_input(output),
              "tensors must be contiguous CUDA tensors");
  TORCH_CHECK(input.dim() == 2, "input must be [batch, 2*hidden]");
  TORCH_CHECK(input.size(1) % 2 == 0, "input hidden must be even");
  const int64_t B = input.size(0);
  const int64_t D = input.size(1) / 2;
  TORCH_CHECK(output.dim() == 2 && output.size(0) == B && output.size(1) == D,
              "output must be [batch, hidden]");
  TORCH_CHECK(input.scalar_type() == output.scalar_type(),
              "input/output dtypes must match");
  TORCH_CHECK(input.device() == output.device(), "tensors must share one device");

  const int vec = input.scalar_type() == torch::kFloat32
                      ? (D % 4 == 0 ? 4 : 1)
                      : (D % 2 == 0 ? 2 : 1);
  const int gx =
      (int)((D / vec + BLOCK_SIZE - 1) / BLOCK_SIZE);
  const dim3 grid(gx > 0 ? (uint32_t)gx : 1u, (uint32_t)B);
  const dim3 block(BLOCK_SIZE);
  auto stream = at::cuda::getCurrentCUDAStream();

#define LAUNCH_SILU(T, KERN)                                             \
  KERN<<<grid, block, 0, stream>>>(                                      \
      reinterpret_cast<const T*>(input.data_ptr()),                      \
      reinterpret_cast<T*>(output.data_ptr()), (int32_t)D)
  switch (input.scalar_type()) {
    case torch::kFloat32:
      LAUNCH_SILU(float, silu_and_mul_float_kernel);
      break;
    case torch::kFloat16:
      LAUNCH_SILU(__half, silu_and_mul_half_kernel);
      break;
    case torch::kBFloat16:
      LAUNCH_SILU(__nv_bfloat16, silu_and_mul_bf16_kernel);
      break;
    default:
      TORCH_CHECK(false, "silu_and_mul candidate: unsupported dtype");
  }
#undef LAUNCH_SILU
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "silu_and_mul candidate launch failed: ",
              cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sgl_silu_mul", &sgl_silu_and_mul,
        "Astra-parity candidate: silu(x) * gate, __half2 vectorized + fast "
        "math");
}
