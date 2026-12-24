#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {
namespace {

// One CTA per 8192-element row. Match v41f_wv_o_proj's BF16 row maximum,
// FP32 inverse and conversion order. Inverting the rounded scale instead can
// move an FP8 value across a rounding boundary.
__global__ void wo_quant_kernel(const uint4* input, uint2* output, float* scales) {
  constexpr int threads = 256;
  const int tid = threadIdx.x;
  const int base = blockIdx.x * 1024 + tid;
  __shared__ unsigned maxima[8];
  uint4 values[4];
  unsigned peak = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = input[base + i * threads];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned word = reinterpret_cast<unsigned*>(&values[i])[j] & 0x7fff7fff;
      peak = __vmaxu2(peak, word);
    }
  }
  peak = max(peak >> 16, peak & 65535u);
#pragma unroll
  for (int step = 16; step; step >>= 1)
    peak = max(peak, __shfl_xor_sync(0xffffffff, peak, step));
  if (tid % 32 == 0) maxima[tid / 32] = peak;
  __syncthreads();
  peak = maxima[tid % 8];
#pragma unroll
  for (int step = 4; step; step >>= 1)
    peak = max(peak, __shfl_xor_sync(0xffffffff, peak, step));
  const float amax = fmaxf(__uint_as_float(peak << 16), 1e-10f);
  if (tid == 0) scales[blockIdx.x] = amax * (1.f / 448.f);
  const float inv = __fdividef(448.f, amax);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint2 codes;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned word = reinterpret_cast<unsigned*>(&values[i])[j];
      const float lo = __uint_as_float(word << 16) * inv;
      const float hi = __uint_as_float(word & 0xffff0000u) * inv;
      reinterpret_cast<uint16_t*>(&codes)[j] =
          __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
    }
    output[base + i * threads] = codes;
  }
}

void wo_quant(tvm::ffi::TensorView x, tvm::ffi::TensorView q, tvm::ffi::TensorView s) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  RuntimeCheck(x.ndim() == 2, "Expected WO matrix");
  const int64_t m = x.size(0);
  RuntimeCheck(m == 32 || m == 64 || m == 96 || m == 256,
               "Unsupported WO row count");
  TensorMatcher({m, 8192}).with_dtype<__nv_bfloat16>().with_device(device).verify(x);
  TensorMatcher({m, 8192}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q);
  TensorMatcher({m, 1}).with_dtype<float>().with_device(device).verify(s);
  RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
               reinterpret_cast<uintptr_t>(q.data_ptr()) % 8 == 0, "Unaligned WO quantization");
  LaunchKernel(static_cast<uint32_t>(m), 256, x.device())(wo_quant_kernel, static_cast<const uint4*>(x.data_ptr()),
                                    static_cast<uint2*>(q.data_ptr()), static_cast<float*>(s.data_ptr()));
}

}  // namespace
}  // namespace sglang
