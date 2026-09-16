// Candidate for the Astra-parity task `fused_add_rmsnorm`.
//
// Clean-room implementation of the optimization PUBLISHED by Astra
// (arXiv:2509.07506v2, Section 5.3 / Figure 3; repo layout of
// Anjiang-Wei/Astra test/rms/): a single fused kernel per row whose
// sum-of-squares reduction keeps partial sums in registers and finishes
// with an intra-warp __shfl_down_sync butterfly plus one small
// shared-memory inter-warp finalize — replacing the shared-memory tree
// reduction with a __syncthreads() at every step; fp32 compute; float4
// vectorized loads/stores when hidden_size % 4 == 0; fmaf accumulation.
// Not a verbatim copy of Astra's source (repo rule: short factual
// citations only) — technique-level re-implementation.
//
// SEMANTIC DELTA vs stock sgl_kernel.fused_add_rmsnorm (documented in
// experiments/astra_parity/README.md): like Astra's extracted kernel
// (test/rms/rms_v1.cu and rms_ultimate.cu), this candidate updates ONLY
// `input` in place; it does not write the running sum back to `residual`.
// The parity bench therefore compares the normalized `input` only.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <cstdint>

namespace {

constexpr int BLOCK_SIZE = 512;
constexpr int NUM_WARPS = BLOCK_SIZE / 32;

__global__ void fused_add_rmsnorm_kernel(float* __restrict__ input,
                                         const float* __restrict__ residual,
                                         const float* __restrict__ weight,
                                         int32_t hidden_size, float eps) {
  const int stride = blockDim.x;
  const int64_t row = blockIdx.x + (int64_t)blockIdx.y * gridDim.x;
  const float* in_row = input + row * hidden_size;
  const float* res_row = residual + row * hidden_size;
  // Stage-3 compile fix (2026-09-15): pass 2 writes input in place, so it
  // needs a non-const view of the same row (input is float* __restrict__).
  float* out_row = input + row * hidden_size;

  // Pass 1: x = input + residual; sum of squares in registers.
  float sum = 0.0f;
  const bool can_vec4 = (hidden_size & 3) == 0;
  if (can_vec4) {
    const int n4 = hidden_size >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in_row);
    const float4* res4 = reinterpret_cast<const float4*>(res_row);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
    for (int i = threadIdx.x; i < n4; i += stride) {
      const float4 a = in4[i];
      const float4 r = res4[i];
      const float x0 = a.x + r.x, x1 = a.y + r.y, x2 = a.z + r.z, x3 = a.w + r.w;
      acc.x = fmaf(x0, x0, acc.x);
      acc.y = fmaf(x1, x1, acc.y);
      acc.z = fmaf(x2, x2, acc.z);
      acc.w = fmaf(x3, x3, acc.w);
    }
    sum = (acc.x + acc.y) + (acc.z + acc.w);
  } else {
    for (int i = threadIdx.x; i < hidden_size; i += stride) {
      const float x = in_row[i] + res_row[i];
      sum = fmaf(x, x, sum);
    }
  }

  // ---- intra-warp register reduction (Astra Fig. 3) ----
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  __shared__ float warp_sums[NUM_WARPS];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    warp_sums[warp] = sum;
  }
  __syncthreads();
  if (warp == 0) {
    sum = lane < NUM_WARPS ? warp_sums[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
      warp_sums[0] = rsqrtf(sum / (float)hidden_size + eps);
    }
  }
  __syncthreads();
  const float scale = warp_sums[0];

  // Pass 2: input = x * scale * weight (x recomputed from the same reads).
  if (can_vec4) {
    const int n4 = hidden_size >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in_row);
    const float4* res4 = reinterpret_cast<const float4*>(res_row);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* out4 = reinterpret_cast<float4*>(out_row);  // in-place update
#pragma unroll 4
    for (int i = threadIdx.x; i < n4; i += stride) {
      const float4 a = in4[i];
      const float4 r = res4[i];
      const float4 w = w4[i];
      float4 o;
      o.x = fmaf(a.x + r.x, scale, 0.0f) * w.x;
      o.y = fmaf(a.y + r.y, scale, 0.0f) * w.y;
      o.z = fmaf(a.z + r.z, scale, 0.0f) * w.z;
      o.w = fmaf(a.w + r.w, scale, 0.0f) * w.w;
      out4[i] = o;
    }
  } else {
    for (int i = threadIdx.x; i < hidden_size; i += stride) {
      const float x = in_row[i] + res_row[i];
      out_row[i] = x * scale * weight[i];
    }
  }
}

bool check_input(const torch::Tensor& t) {
  return t.is_cuda() && t.is_contiguous();
}

}  // namespace

void sgl_fused_add_rmsnorm(torch::Tensor input, torch::Tensor residual,
                           torch::Tensor weight, double eps,
                           bool /*enable_pdl*/) {
  TORCH_CHECK(check_input(input) && check_input(residual) && check_input(weight),
              "tensors must be contiguous CUDA tensors");
  TORCH_CHECK(input.dim() == 2, "input must be [batch, hidden]");
  TORCH_CHECK(input.sizes() == residual.sizes(), "input/residual shapes must match");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == input.size(1),
              "weight must be [hidden]");
  TORCH_CHECK(input.device() == residual.device() && input.device() == weight.device(),
              "all tensors must share one device");
  const int64_t batch = input.size(0);
  const int64_t hidden = input.size(1);

  // Astra's wrapper computes in fp32 regardless of caller dtype
  // (test/rms/rmsnorm_test.py feeds fp32 tensors end to end).
  auto in_f32 = input.to(torch::kFloat32);
  auto res_f32 = residual.to(torch::kFloat32);
  auto w_f32 = weight.to(torch::kFloat32);

  const int gx = (int)std::min<int64_t>(batch, 65535);
  const int gy = (int)((batch + gx - 1) / gx);
  const dim3 grid(gx, gy);
  const dim3 block(BLOCK_SIZE);
  auto stream = at::cuda::getCurrentCUDAStream();
  fused_add_rmsnorm_kernel<<<grid, block, 0, stream>>>(
      in_f32.data_ptr<float>(), res_f32.data_ptr<float>(), w_f32.data_ptr<float>(),
      (int32_t)hidden, (float)eps);
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "fused_add_rmsnorm candidate launch failed: ",
              cudaGetErrorString(err));

  // Write the normed result back in the caller's original dtype (Astra's
  // wrapper behavior: input.copy_(input_f32.to(input.scalar_type()))).
  input.copy_(in_f32.to(input.scalar_type()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sgl_fused_add_rmsnorm", &sgl_fused_add_rmsnorm,
        "Astra-parity candidate: fused add + RMSNorm, warp-shuffle reduction "
        "(updates input only)");
}
