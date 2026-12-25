package autograd

import (
	"unsafe"

	"github.com/yh2237/gograd/cuda"
)

const quantizedKernelSource = `
__device__ __forceinline__ float q8_dot_4(const float* x, int v) {
  return x[0] * (float)(signed char)(v & 0xff)
       + x[1] * (float)(signed char)((v >> 8) & 0xff)
       + x[2] * (float)(signed char)((v >> 16) & 0xff)
       + x[3] * (float)(signed char)((v >> 24) & 0xff);
}

__device__ __forceinline__ void q4_acc4(float* sum, const float* xl, const float* xh, unsigned int v) {
  int b0 = (int)(v & 0xffu);
  int b1 = (int)((v >> 8) & 0xffu);
  int b2 = (int)((v >> 16) & 0xffu);
  int b3 = (int)((v >> 24) & 0xffu);
  *sum += xl[0] * (float)((b0 & 0xf) - 8) + xh[0] * (float)((b0 >> 4) - 8);
  *sum += xl[1] * (float)((b1 & 0xf) - 8) + xh[1] * (float)((b1 >> 4) - 8);
  *sum += xl[2] * (float)((b2 & 0xf) - 8) + xh[2] * (float)((b2 >> 4) - 8);
  *sum += xl[3] * (float)((b3 & 0xf) - 8) + xh[3] * (float)((b3 >> 4) - 8);
}

__device__ __forceinline__ float q4_seg_dot(const float* x, const unsigned char* p, int n, int aligned) {
  float sum = 0.0f;
  int full = n & ~15;
  if (aligned) {
    for (int i = 0; i < full; i += 16) {
      const unsigned char* bp = p + (i >> 1);
      unsigned int v0 = *reinterpret_cast<const unsigned int*>(bp);
      unsigned int v1 = *reinterpret_cast<const unsigned int*>(bp + 4);
      q4_acc4(&sum, x + i, x + i + 8, v0);
      q4_acc4(&sum, x + i + 4, x + i + 12, v1);
    }
  } else {
    for (int i = 0; i < full; i += 16) {
      const unsigned char* bp = p + (i >> 1);
      for (int j = 0; j < 8; j++) {
        int b = (int)bp[j];
        sum += x[i + j] * (float)((b & 0xf) - 8) + x[i + 8 + j] * (float)((b >> 4) - 8);
      }
    }
  }
  int byteOff = full >> 1;
  for (int i = full; i < n; i += 2) {
    int b = (int)p[byteOff++];
    sum += x[i] * (float)((b & 0xf) - 8);
    if (i + 1 < n) sum += x[i + 1] * (float)((b >> 4) - 8);
  }
  return sum;
}

extern "C" __global__ void q8_linear_f(
    const float* x, const signed char* w, const float* scales,
    const float* bias, float* out, int rows, int inF, int outF, int hasBias) {
  if (rows <= 4) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int o = blockIdx.x * (blockDim.x >> 5) + warp;
    int row = blockIdx.y;
    if (o >= outF || row >= rows) return;
    const float* xr = x + (long long)row * inF;
    const signed char* wr = w + (long long)o * inF;
    float sum = 0.0f;
    if ((inF & 3) == 0) {
      const int* wr4 = reinterpret_cast<const int*>(wr);
      int n4 = inF >> 2;
      for (int i = lane; i < n4; i += 32) {
        sum += q8_dot_4(xr + (i << 2), wr4[i]);
      }
    } else {
      for (int k = lane; k < inF; k += 32) {
        sum += xr[k] * (float)wr[k];
      }
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) {
      float val = sum * scales[o];
      if (hasBias) val += bias[o];
      out[(long long)row * outF + o] = val;
    }
  } else {
    int tx = threadIdx.x & 15;
    int ty = threadIdx.x >> 4;
    int o = blockIdx.x * 16 + tx;
    int row = blockIdx.y * 16 + ty;
    if (o >= outF || row >= rows) return;
    const float* xr = x + (long long)row * inF;
    const signed char* wr = w + (long long)o * inF;
    float sum = 0.0f;
    if ((inF & 3) == 0) {
      const int* wr4 = reinterpret_cast<const int*>(wr);
      int n4 = inF >> 2;
      for (int i = 0; i < n4; i++) {
        sum += q8_dot_4(xr + (i << 2), wr4[i]);
      }
    } else {
      for (int k = 0; k < inF; k++) {
        sum += xr[k] * (float)wr[k];
      }
    }
    float val = sum * scales[o];
    if (hasBias) val += bias[o];
    out[(long long)row * outF + o] = val;
  }
}

extern "C" __global__ void q4_linear_f(
    const float* x, const unsigned char* w, const float* scales,
    const float* bias, float* out, int rows, int inF, int outF,
    int groupSize, int numGroups, int rowBytes, int hasBias) {
  if (rows <= 4) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int o = blockIdx.x * (blockDim.x >> 5) + warp;
    int row = blockIdx.y;
    if (o >= outF || row >= rows) return;
    const float* xr = x + (long long)row * inF;
    const unsigned char* wr = w + (long long)o * rowBytes;
    const float* sc = scales + (long long)o * numGroups;
    float acc = 0.0f;
    for (int g = 0; g < numGroups; g++) {
      int gStart = g * groupSize;
      int gLen = inF - gStart;
      if (gLen > groupSize) gLen = groupSize;
      int full = gLen & ~15;
      float sum = 0.0f;
      for (int rel = lane; rel < gLen; rel += 32) {
        int k = gStart + rel;
        int b;
        int nib;
        if (rel < full) {
          int chunk = rel >> 4;
          int within = rel & 15;
          int byteIdx = (gStart >> 1) + (chunk << 3) + (within & 7);
          b = (int)wr[byteIdx];
          nib = (within < 8) ? (b & 0xf) : (b >> 4);
        } else {
          int tail = rel - full;
          int byteIdx = ((gStart + full) >> 1) + (tail >> 1);
          b = (int)wr[byteIdx];
          nib = (tail & 1) ? (b >> 4) : (b & 0xf);
        }
        sum += xr[k] * (float)(nib - 8);
      }
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
      if (lane == 0) acc += sum * sc[g];
    }
    if (lane == 0) {
      if (hasBias) acc += bias[o];
      out[(long long)row * outF + o] = acc;
    }
  } else {
    int tx = threadIdx.x & 15;
    int ty = threadIdx.x >> 4;
    int o = blockIdx.x * 16 + tx;
    int row = blockIdx.y * 16 + ty;
    if (o >= outF || row >= rows) return;
    const float* xr = x + (long long)row * inF;
    const unsigned char* wr = w + (long long)o * rowBytes;
    const float* sc = scales + (long long)o * numGroups;
    int aligned = (rowBytes & 3) == 0 && (((unsigned long long)w) & 3) == 0;
    float acc = 0.0f;
    for (int g = 0; g < numGroups; g++) {
      int gStart = g * groupSize;
      int gLen = inF - gStart;
      if (gLen > groupSize) gLen = groupSize;
      acc += q4_seg_dot(xr + gStart, wr + (gStart >> 1), gLen, aligned) * sc[g];
    }
    if (hasBias) acc += bias[o];
    out[(long long)row * outF + o] = acc;
  }
}
`

var quantizedKernelCache cuda.KernelCache

var quantizedKernelNames = []string{"q8_linear_f", "q4_linear_f"}

func quantizedKernel(name string) *cuda.Kernel {
	functions, err := quantizedKernelCache.Get(quantizedKernelSource, quantizedKernelNames...)
	if err != nil {
		panic(err)
	}
	return functions[name]
}

func quantizedLaunchGrid(name string, grid, block [3]int, args ...unsafe.Pointer) {
	if grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0 {
		return
	}
	timedGPU(name, func() error {
		return quantizedKernel(name).Launch(grid, block, 0, nil, args)
	})
}

func quantizedRawBytes[T any](values []T) []byte {
	if len(values) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&values[0])), len(values)*int(unsafe.Sizeof(values[0])))
}

func quantizedUploadBuffer(data []byte) (*cuda.Buffer, error) {
	if len(data) == 0 {
		return nil, nil
	}
	buf, err := cuda.Alloc(len(data))
	if err != nil {
		return nil, err
	}
	if err := buf.CopyFromHost(data); err != nil {
		buf.Free()
		return nil, err
	}
	return buf, nil
}

func freeQuantizedBuffers(buffers ...**cuda.Buffer) {
	for _, b := range buffers {
		if *b != nil {
			(*b).Free()
			*b = nil
		}
	}
}
