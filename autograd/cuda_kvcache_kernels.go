package autograd

import (
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

const kvCacheSource = `
extern "C" __global__ void kv_copy_strided(const float* src, float* dst, int n, int srcSeq, int srcCap, int dstOffset, int headDim, int dstCap) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int d = i % headDim;
  int r = i / headDim;
  int s = r % srcSeq;
  int bh = r / srcSeq;
  long long si = ((long long)bh * srcCap + s) * headDim + d;
  long long di = ((long long)bh * dstCap + dstOffset + s) * headDim + d;
  dst[di] = src[si];
}
`

var kvCacheKernelCache cuda.KernelCache

func kvCacheLaunch(name string, n int, args ...unsafe.Pointer) {
	if n <= 0 {
		return
	}
	functions, err := kvCacheKernelCache.Get(kvCacheSource, "kv_copy_strided")
	if err != nil {
		panic(err)
	}
	timedGPU(name, func() error {
		return functions[name].Launch([3]int{(n + 255) / 256, 1, 1}, [3]int{256, 1, 1}, 0, nil, args)
	})
}

func kvCopyStrided(src, dst *cuda.Buffer, n, srcSeq, srcCap, dstOffset, headDim, dstCap int) {
	if n <= 0 || srcSeq <= 0 || srcCap <= 0 || headDim <= 0 {
		return
	}
	sp, dp := ptr(src), ptr(dst)
	count, seq, sc, off := int32(n), int32(srcSeq), int32(srcCap), int32(dstOffset)
	dim, cap := int32(headDim), int32(dstCap)
	kvCacheLaunch("kv_copy_strided", n,
		unsafe.Pointer(&sp), unsafe.Pointer(&dp), unsafe.Pointer(&count), unsafe.Pointer(&seq),
		unsafe.Pointer(&sc), unsafe.Pointer(&off), unsafe.Pointer(&dim), unsafe.Pointer(&cap))
}

func newKVCacheCUDATensor(buf *cuda.Buffer, shape []int) *Tensor {
	t := &Tensor{buf: buf, storage: deviceStorage(buf), DType: Float32, Device: tensor.CUDA}
	t.initShapeStrides(shape)
	return t
}
