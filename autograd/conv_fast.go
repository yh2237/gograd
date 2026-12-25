package autograd

import (
	"runtime"
	"sync"

	"github.com/yh2237/gograd/tensor"
)

// Conv1dGEMM lowers odd-kernel, same-padded convolution to matrix products.
func Conv1dGEMM(x, w, b *Tensor, dilation int) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceConv1d(x, w, b, 1, 0, dilation, true)
	}
	useCUDA := dispatchBackend("conv1d_gemm", x.Device)
	return conv1dGEMM(x, w, b, 1, 0, dilation, true, useCUDA)
}

// Conv1dGEMMStride applies a time-major 1D convolution with explicit stride,
// symmetric padding and dilation. Weights have shape [out, in, kernel].
func Conv1dGEMMStride(x, w, b *Tensor, stride, padding, dilation int) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceConv1d(x, w, b, stride, padding, dilation, false)
	}
	useCUDA := dispatchBackend("conv1d_gemm_stride", x.Device)
	return conv1dGEMM(x, w, b, stride, padding, dilation, false, useCUDA)
}

func conv1dGEMM(x, w, b *Tensor, stride, padding, dilation int, legacy, useCUDA bool) *Tensor {
	same(x, w, b)
	x, w = x.Contiguous(), w.Contiguous()
	if b != nil {
		b = b.Contiguous()
	}
	s := x.Shape
	if len(s) != 3 || len(w.Shape) != 3 || w.Shape[1] != s[2] || (b != nil && b.Numel() != w.Shape[0]) || w.Shape[2] < 1 || stride < 1 || padding < 0 || dilation < 1 || (legacy && w.Shape[2]%2 != 1) {
		panic("autograd: conv1d shape")
	}
	if !legacy {
		return conv1dGEMMStrided(x, w, b, stride, padding, dilation, useCUDA)
	}
	if useCUDA {
		return gpuConv1d(x, w, b, dilation)
	}
	bs, t, ci, co, k := s[0], s[1], s[2], w.Shape[0], w.Shape[2]
	rows, depth := bs*t, ci*k
	half := k / 2
	var cols []float32
	if k == 1 {
		cols = x.Data
	} else {
		cols = cpuAllocUninit(rows * depth)
		parallelForWork(rows, depth, func(startRow, endRow int) {
			for r := startRow; r < endRow; r++ {
				n, at := r/t, r%t
				dstRow := cols[r*depth : (r+1)*depth]
				for j := 0; j < k; j++ {
					src := at + (j-half)*dilation
					if src >= 0 && src < t {
						srcRow := x.Data[(n*t+src)*ci : (n*t+src+1)*ci]
						for i := 0; i < ci; i++ {
							dstRow[i*k+j] = srcRow[i]
						}
					} else {
						for i := 0; i < ci; i++ {
							dstRow[i*k+j] = 0
						}
					}
				}
			}
		})
	}
	v := cpuAllocUninit(rows * co)
	if !w.intermediate && rows > 4 {
		if packed, ok := w.storage.tryPackedB(w.Data, co, depth, true); ok {
			tensor.SGEMMPackedWorkers(false, rows, co, depth, cols, packed, v, false, runtime.GOMAXPROCS(0))
		} else {
			tensor.SGEMMOp(v, cols, w.Data, rows, co, depth, false, true)
		}
	} else {
		tensor.SGEMMOp(v, cols, w.Data, rows, co, depth, false, true)
	}
	if b != nil {
		bd := b.Data
		parallelForWork(rows, co, func(startRow, endRow int) {
			for r := startRow; r < endRow; r++ {
				avxAddAccum(v[r*co:(r+1)*co], bd)
			}
		})
	}
	parents := []*Tensor{x, w}
	if b != nil {
		parents = append(parents, b)
	}
	r := result(v, []int{bs, t, co}, parents, func(g []float32) {
		if b != nil && b.RequiresGrad {
			db := b.ensureGradCPU()
			var mu sync.Mutex
			parallelForWork(rows, co, func(startRow, endRow int) {
				if startRow == 0 && endRow == rows {
					for row := 0; row < rows; row++ {
						avxAddAccum(db, g[row*co:(row+1)*co])
					}
					return
				}
				local := cpuAlloc(co)
				defer cpuRelease(local)
				for row := startRow; row < endRow; row++ {
					avxAddAccum(local, g[row*co:(row+1)*co])
				}
				mu.Lock()
				avxAddAccum(db, local)
				mu.Unlock()
			})
		}
		if w.RequiresGrad {
			dw := cpuAllocUninit(len(w.Data))
			tensor.SGEMMOp(dw, g, cols, co, depth, rows, true, false)
			w.addGradPooled(dw)
		}
		if x.RequiresGrad {
			if k == 1 {
				dx := cpuAllocUninit(len(x.Data))
				tensor.SGEMM(dx, g, w.Data, rows, depth, co)
				x.addGradPooled(dx)
			} else {
				dcols := cpuAllocUninit(len(cols))
				tensor.SGEMM(dcols, g, w.Data, rows, depth, co)
				dx := x.ensureGradCPU()
				parallelForWork(bs, t*depth, func(startBatch, endBatch int) {
					for n := startBatch; n < endBatch; n++ {
						for at := 0; at < t; at++ {
							srcRow := dcols[(n*t+at)*depth : (n*t+at+1)*depth]
							for j := 0; j < k; j++ {
								src := at + (j-half)*dilation
								if uint(src) < uint(t) {
									dstRow := dx[(n*t+src)*ci : (n*t+src+1)*ci]
									off := j
									for i := 0; i < ci; i++ {
										dstRow[i] += srcRow[off]
										off += k
									}
								}
							}
						}
					}
				})
				cpuRelease(dcols)
			}
		}
	})
	if k != 1 {
		if !r.RequiresGrad {
			cpuRelease(cols)
		} else {
			r.auxCPU = [][]float32{cols}
		}
	}
	return r
}
