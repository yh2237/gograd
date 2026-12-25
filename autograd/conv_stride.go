package autograd

import (
	"runtime"
	"sync"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/kernels"
	"github.com/yh2237/gograd/tensor"
)

func conv1dGEMMStrided(x, w, b *Tensor, stride, padding, dilation int, useCUDA bool) *Tensor {
	bs, length, ci, co, k := x.Shape[0], x.Shape[1], x.Shape[2], w.Shape[0], w.Shape[2]
	span := dilation*(k-1) + 1
	if length+2*padding < span {
		panic("autograd: conv1d shape")
	}
	outLength := (length+2*padding-span)/stride + 1
	rows, depth := bs*outLength, ci*k
	if useCUDA {
		return gpuConv1dStride(x, w, b, bs, length, ci, co, k, outLength, rows, depth, stride, padding, dilation)
	}
	xd := x.Data
	zeroCopy := k == 1 && stride == 1 && padding == 0
	var cols []float32
	if zeroCopy {
		cols = xd
	} else {
		cols = cpuAllocUninit(rows * depth)
		parallelForWork(rows, depth, func(startRow, endRow int) {
			for row := startRow; row < endRow; row++ {
				n, at := row/outLength, row%outLength
				dst := cols[row*depth : (row+1)*depth]
				base := at*stride - padding
				for c := 0; c < ci; c++ {
					dstC := dst[c*k : (c+1)*k]
					xBase := n*length*ci + c
					for tap := 0; tap < k; tap++ {
						src := base + tap*dilation
						if uint(src) < uint(length) {
							dstC[tap] = xd[xBase+src*ci]
						} else {
							dstC[tap] = 0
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
			for row := startRow; row < endRow; row++ {
				avxAddAccum(v[row*co:(row+1)*co], bd)
			}
		})
	}
	parents := []*Tensor{x, w}
	if b != nil {
		parents = append(parents, b)
	}
	r := result(v, []int{bs, outLength, co}, parents, func(g []float32) {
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
			if zeroCopy {
				dx := cpuAllocUninit(len(xd))
				tensor.SGEMMOp(dx, g, w.Data, rows, ci, co, false, false)
				x.addGradPooled(dx)
			} else {
				dcols := cpuAllocUninit(rows * depth)
				tensor.SGEMM(dcols, g, w.Data, rows, depth, co)
				starts := make([]int, length+1)
				validTap := make([]int, 0, length*k)
				validAt := make([]int, 0, length*k)
				for src := 0; src < length; src++ {
					starts[src] = len(validTap)
					for tap := 0; tap < k; tap++ {
						num := src + padding - tap*dilation
						if num < 0 || num%stride != 0 {
							continue
						}
						if at := num / stride; at < outLength {
							validTap = append(validTap, tap)
							validAt = append(validAt, at)
						}
					}
				}
				starts[length] = len(validTap)
				dx := cpuAllocUninit(len(x.Data))
				parallelForWork(bs*length, ci*k, func(startRow, endRow int) {
					for row := startRow; row < endRow; row++ {
						n, src := row/length, row%length
						dst := dx[row*ci : (row+1)*ci]
						clear(dst)
						baseD := n * outLength * depth
						for idx := starts[src]; idx < starts[src+1]; idx++ {
							tap, at := validTap[idx], validAt[idx]
							dBase := baseD + at*depth + tap
							for c := 0; c < ci; c++ {
								dst[c] += dcols[dBase+c*k]
							}
						}
					}
				})
				cpuRelease(dcols)
				x.addGradPooled(dx)
			}
		}
	})
	if !r.RequiresGrad {
		if !zeroCopy {
			cpuRelease(cols)
		}
	} else if !zeroCopy {
		r.auxCPU = [][]float32{cols}
	}
	return r
}

func gpuConv1dStride(x, w, b *Tensor, bs, length, ci, co, k, outLength, rows, depth, stride, padding, dilation int) *Tensor {
	options := executionOptions(x, w, b)
	cols := mustAlloc(rows * depth)
	out := mustAlloc(rows * co)
	timedGPU("conv_im2col_stride", func() error {
		return kernels.Im2colStride(x.buf, cols, bs, ci, length, k, outLength, stride, padding, dilation)
	})
	var cols16 *cuda.Buffer
	var wp16 uintptr
	var wLease *tensorStorage
	if options.BF16Autocast {
		cols16 = castBF16(cols.Pointer(), rows*depth)
		wp16, wLease = w.ensureBF16Lease()
	}
	timedGPU("conv_forward_sgemm", func() error {
		return options.gemmSinglePrepared(rows, co, depth, false, true, cols.Pointer(), ptr(cols16), w.buf.Pointer(), wp16, out.Pointer(), 0)
	})
	timedGPU("conv_bias", func() error {
		if b == nil {
			return nil
		}
		return kernels.AddBiasColumns(out, b.buf, rows, co)
	})
	parents := []*Tensor{x, w}
	if b != nil {
		parents = append(parents, b)
	}
	r := resultGPU(out, []int{bs, outLength, co}, parents, func(g *cuda.Buffer) {
		var g16 *cuda.Buffer
		if options.BF16Autocast && (w.RequiresGrad || x.RequiresGrad) {
			g16 = castBF16(g.Pointer(), g.Size()/4)
			defer g16.Free()
		}
		if dw := w.ensureGradGPU(); dw != nil {
			timedGPU("conv_dw_sgemm", func() error {
				return options.gemmSinglePrepared(co, depth, rows, true, false, g.Pointer(), ptr(g16), cols.Pointer(), ptr(cols16), dw.Pointer(), 1)
			})
		}
		if b != nil {
			if db := b.ensureGradGPU(); db != nil {
				timedGPU("conv_db", func() error { return kernels.ColumnSum(g, db, rows, co) })
			}
		}
		if dx := x.ensureGradGPU(); dx != nil {
			dcols := mustAlloc(rows * depth)
			defer dcols.Free()
			timedGPU("conv_dx_sgemm", func() error {
				return options.gemmSinglePrepared(rows, depth, co, false, false, g.Pointer(), ptr(g16), w.buf.Pointer(), wp16, dcols.Pointer(), 0)
			})
			timedGPU("conv_col2im_stride", func() error {
				return kernels.Col2imStride(dcols, dx, bs, ci, length, k, outLength, stride, padding, dilation)
			})
		}
	})
	if r.RequiresGrad {
		r.aux = []*cuda.Buffer{cols}
		if cols16 != nil {
			r.aux = append(r.aux, cols16)
		}
		if wLease != nil {
			r.savedLeases = append(r.savedLeases, wLease)
		}
	} else {
		cols.Free()
		if cols16 != nil {
			cols16.Free()
		}
		if wLease != nil {
			wLease.release()
		}
	}
	return r
}
