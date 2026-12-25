package autograd

import "github.com/yh2237/gograd/cuda"

// Conv1dGEMM lowers odd-kernel, same-padded convolution to matrix products.
func Conv1dGEMM(x, w, b *Tensor, dilation int) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceConv1d(x, w, b, 1, 0, dilation, true)
	}
	useCUDA := dispatchBackend("conv1d_gemm", x.Device)
	x, w, b = validateConv1d(x, w, b, 1, 0, dilation, true)
	if x.Shape[1] == 0 {
		return emptyConv1dResult(x, w, b, []int{x.Shape[0], 0, w.Shape[0]}, useCUDA)
	}
	return conv1dGEMMStrided(x, w, b, 1, (w.Shape[2]/2)*dilation, dilation, useCUDA)
}

func emptyConv1dResult(x, w, b *Tensor, shape []int, useCUDA bool) *Tensor {
	parents := []*Tensor{x, w}
	if b != nil {
		parents = append(parents, b)
	}
	if useCUDA {
		return resultGPU(mustAlloc(0), shape, parents, func(*cuda.Buffer) {})
	}
	return result(cpuAlloc(0), shape, parents, func([]float32) {})
}

// Conv1dGEMMStride applies a time-major 1D convolution with explicit stride,
// symmetric padding and dilation. Weights have shape [out, in, kernel].
func Conv1dGEMMStride(x, w, b *Tensor, stride, padding, dilation int) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceConv1d(x, w, b, stride, padding, dilation, false)
	}
	useCUDA := dispatchBackend("conv1d_gemm_stride", x.Device)
	x, w, b = validateConv1d(x, w, b, stride, padding, dilation, false)
	return conv1dGEMMStrided(x, w, b, stride, padding, dilation, useCUDA)
}

func validateConv1d(x, w, b *Tensor, stride, padding, dilation int, odd bool) (*Tensor, *Tensor, *Tensor) {
	same(x, w, b)
	x, w = x.Contiguous(), w.Contiguous()
	if b != nil {
		b = b.Contiguous()
	}
	s := x.Shape
	if len(s) != 3 || len(w.Shape) != 3 || w.Shape[1] != s[2] || (b != nil && b.Numel() != w.Shape[0]) || w.Shape[2] < 1 || stride < 1 || padding < 0 || dilation < 1 || (odd && w.Shape[2]%2 != 1) {
		panic("autograd: conv1d shape")
	}
	return x, w, b
}
