package autograd

import (
	"unsafe"

	"github.com/yh2237/gograd/cuda"
)

const halfKernelSource = `
__device__ unsigned short f32_to_f16_bits(float x) {
  unsigned int bits = __float_as_uint(x);
  unsigned short sign = (unsigned short)((bits >> 16) & 0x8000u);
  if ((bits & 0x7fffffffu) == 0u) return sign;
  int exp = (int)((bits >> 23) & 0xffu) - 127;
  unsigned int frac = bits & 0x7fffffu;
  if (exp == 128) {
    if (frac == 0u) return (unsigned short)(sign | 0x7c00u);
    unsigned int payload = frac >> 13;
    if (payload == 0u) payload = 1u;
    return (unsigned short)(sign | 0x7c00u | payload);
  }
  if (exp < -14) {
    if (exp < -25) return sign;
    unsigned int shift = (unsigned int)(-exp - 1);
    unsigned int sig = 0x800000u | frac;
    unsigned int q = sig >> shift;
    unsigned int rem = sig & ((1u << shift) - 1u);
    unsigned int halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (q & 1u) == 1u)) q++;
    return (unsigned short)(sign | (unsigned short)q);
  }
  if (exp > 15) return (unsigned short)(sign | 0x7c00u);
  unsigned int mant = frac >> 13;
  unsigned int rem = frac & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) == 1u)) {
    mant++;
    if (mant == 0x400u) {
      mant = 0u;
      exp++;
      if (exp > 15) return (unsigned short)(sign | 0x7c00u);
    }
  }
  return (unsigned short)(sign | ((unsigned int)(exp + 15) << 10) | mant);
}
__device__ float f16_to_f32_bits(unsigned short bits) {
  unsigned int sign = (unsigned int)(bits >> 15) << 31;
  unsigned int exp = (bits >> 10) & 0x1fu;
  unsigned int frac = bits & 0x3ffu;
  if (exp == 0u) {
    if (frac == 0u) return __uint_as_float(sign);
    int e = -14;
    while ((frac & 0x400u) == 0u) { frac <<= 1; e--; }
    frac &= 0x3ffu;
    return __uint_as_float(sign | ((unsigned int)(e + 127) << 23) | (frac << 13));
  }
  if (exp == 0x1fu) {
    if (frac == 0u) return __uint_as_float(sign | 0x7f800000u);
    return __uint_as_float(sign | 0x7fc00000u | (frac << 13));
  }
  return __uint_as_float(sign | ((exp + 112u) << 23) | (frac << 13));
}
__device__ unsigned short f32_to_bf16_bits(float x) {
  unsigned int bits = __float_as_uint(x);
  if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u) {
    unsigned short hi = (unsigned short)(bits >> 16);
    if ((hi & 0x007fu) == 0u) hi |= 0x0040u;
    return hi;
  }
  unsigned int lsb = (bits >> 16) & 1u;
  return (unsigned short)((bits + 0x7fffu + lsb) >> 16);
}
__device__ float bf16_to_f32_bits(unsigned short bits) {
  return __uint_as_float((unsigned int)bits << 16);
}
extern "C" __global__ void f32_to_f16(const float* src, unsigned short* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = f32_to_f16_bits(src[i]);
}
extern "C" __global__ void f16_to_f32(const unsigned short* src, float* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = f16_to_f32_bits(src[i]);
}
extern "C" __global__ void f32_to_bf16_raw(const float* src, unsigned short* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = f32_to_bf16_bits(src[i]);
}
extern "C" __global__ void bf16_to_f32(const unsigned short* src, float* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = bf16_to_f32_bits(src[i]);
}
extern "C" __global__ void half_bias_add_f(const float* a, const float* b, float* out, int n, int cols) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i % cols];
}
`

var halfKernelCache cuda.KernelCache

var halfKernelNames = []string{
	"f32_to_f16", "f16_to_f32", "f32_to_bf16_raw", "bf16_to_f32", "half_bias_add_f",
}

func halfKernel(name string) *cuda.Kernel {
	functions, err := halfKernelCache.Get(halfKernelSource, halfKernelNames...)
	if err != nil {
		panic(err)
	}
	return functions[name]
}

func launchHalfKernel(name string, n int, args ...unsafe.Pointer) {
	if n <= 0 {
		return
	}
	timedGPU(name, func() error {
		return halfKernel(name).Launch([3]int{(n + 255) / 256, 1, 1}, [3]int{256, 1, 1}, 0, nil, args)
	})
}

func cudaF32ToHalf(src, dst *cuda.Buffer, n int, dtype DType) {
	name := "f32_to_f16"
	if dtype == BFloat16 {
		name = "f32_to_bf16_raw"
	}
	p, q, count := ptr(src), ptr(dst), int32(n)
	launchHalfKernel(name, n, unsafe.Pointer(&p), unsafe.Pointer(&q), unsafe.Pointer(&count))
}

func cudaHalfToF32(src, dst *cuda.Buffer, n int, dtype DType) {
	name := "f16_to_f32"
	if dtype == BFloat16 {
		name = "bf16_to_f32"
	}
	p, q, count := ptr(src), ptr(dst), int32(n)
	launchHalfKernel(name, n, unsafe.Pointer(&p), unsafe.Pointer(&q), unsafe.Pointer(&count))
}

func cudaHalfBiasAdd(y, bias *cuda.Buffer, n, cols int) {
	a, b, out := ptr(y), ptr(bias), ptr(y)
	count, width := int32(n), int32(cols)
	launchHalfKernel("half_bias_add_f", n,
		unsafe.Pointer(&a), unsafe.Pointer(&b), unsafe.Pointer(&out),
		unsafe.Pointer(&count), unsafe.Pointer(&width))
}
