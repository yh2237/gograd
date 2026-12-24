package autograd

import (
	"sync"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
)

func convTransposeDot(a, b []float32) float32 {
	n := len(a)
	var sum float32
	i := 0
	if useCPUAVX2 && n >= 8 {
		sum = dotAVX(&a[0], &b[0], n)
		i = n &^ 7
	}
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func convTransposeAxpy(dst, src []float32, alpha float32) {
	n := len(dst)
	i := 0
	if useCPUAVX2 && n >= 8 {
		axpyAVX(&dst[0], &src[0], n, alpha)
		i = n &^ 7
	}
	for ; i < n; i++ {
		dst[i] += src[i] * alpha
	}
}

func packConvTranspose1dWeight(wd []float32, inC, outC, kernel int) []float32 {
	wp := cpuAllocUninit(kernel * outC * inC)
	for ic := 0; ic < inC; ic++ {
		for oc := 0; oc < outC; oc++ {
			for k := 0; k < kernel; k++ {
				wp[(k*outC+oc)*inC+ic] = wd[(ic*outC+oc)*kernel+k]
			}
		}
	}
	return wp
}

// ConvTranspose1d applies 1D transposed convolution to NLC input [batch, inLen, inC]
// with weight [inC, outC, kernel] and optional bias [outC].
func ConvTranspose1d(x, w, b *Tensor, stride, padding, outputPadding int) *Tensor {
	useCUDA := dispatchBackend("conv_transpose1d", x.Device)
	if b != nil {
		same(x, w, b)
		b = b.Contiguous()
	} else {
		same(x, w)
	}
	x, w = x.Contiguous(), w.Contiguous()
	if len(x.Shape) != 3 || len(w.Shape) != 3 || stride < 1 || padding < 0 || outputPadding < 0 || outputPadding >= stride {
		panic("autograd: invalid ConvTranspose1d arguments")
	}
	batch, inLen, inC := x.Shape[0], x.Shape[1], x.Shape[2]
	outC, kernel := w.Shape[1], w.Shape[2]
	if w.Shape[0] != inC || (b != nil && (len(b.Shape) != 1 || b.Shape[0] != outC)) {
		panic("autograd: ConvTranspose1d channel mismatch")
	}
	outLen := (inLen-1)*stride - 2*padding + kernel + outputPadding
	if outLen <= 0 {
		panic("autograd: ConvTranspose1d output length <= 0")
	}
	outShape := []int{batch, outLen, outC}
	if useCUDA {
		out := mustAlloc(batch * outLen * outC)
		xp, wp, yp := ptr(x.buf), ptr(w.buf), ptr(out)
		var bp uintptr
		if b != nil {
			bp = ptr(b.buf)
		}
		b32, il32, ic32, ol32, oc32, k32, st32, p32 := int32(batch), int32(inLen), int32(inC), int32(outLen), int32(outC), int32(kernel), int32(stride), int32(padding)
		launch("conv_t1d_f", batch*outLen*outC, unsafe.Pointer(&xp), unsafe.Pointer(&wp), unsafe.Pointer(&bp), unsafe.Pointer(&yp), unsafe.Pointer(&b32), unsafe.Pointer(&il32), unsafe.Pointer(&ic32), unsafe.Pointer(&ol32), unsafe.Pointer(&oc32), unsafe.Pointer(&k32), unsafe.Pointer(&st32), unsafe.Pointer(&p32))
		parents := []*Tensor{x, w}
		if b != nil {
			parents = append(parents, b)
		}
		return resultGPU(out, outShape, parents, func(g *cuda.Buffer) {
			gp := ptr(g)
			if dxBuf := x.ensureGradGPU(); dxBuf != nil {
				dxp := ptr(dxBuf)
				launch("conv_t1d_dx", batch*inLen*inC, unsafe.Pointer(&gp), unsafe.Pointer(&wp), unsafe.Pointer(&dxp), unsafe.Pointer(&b32), unsafe.Pointer(&il32), unsafe.Pointer(&ic32), unsafe.Pointer(&ol32), unsafe.Pointer(&oc32), unsafe.Pointer(&k32), unsafe.Pointer(&st32), unsafe.Pointer(&p32))
			}
			if dwBuf := w.ensureGradGPU(); dwBuf != nil {
				dwp := ptr(dwBuf)
				launch("conv_t1d_dw", inC*outC*kernel, unsafe.Pointer(&xp), unsafe.Pointer(&gp), unsafe.Pointer(&dwp), unsafe.Pointer(&b32), unsafe.Pointer(&il32), unsafe.Pointer(&ic32), unsafe.Pointer(&ol32), unsafe.Pointer(&oc32), unsafe.Pointer(&k32), unsafe.Pointer(&st32), unsafe.Pointer(&p32))
			}
			if b != nil {
				if dbBuf := b.ensureGradGPU(); dbBuf != nil {
					dbp := ptr(dbBuf)
					launch("conv_t1d_db", outC, unsafe.Pointer(&gp), unsafe.Pointer(&dbp), unsafe.Pointer(&b32), unsafe.Pointer(&ol32), unsafe.Pointer(&oc32))
				}
			}
		})
	}
	out := cpuAllocUninit(batch * outLen * outC)
	xd, wd := x.Data, w.Data
	var bd []float32
	if b != nil {
		bd = b.Data
	}
	wp := packConvTranspose1dWeight(wd, inC, outC, kernel)
	tapIt := make([]int, outLen*kernel)
	for ot := 0; ot < outLen; ot++ {
		base := ot * kernel
		for k := 0; k < kernel; k++ {
			num := ot + padding - k
			if num >= 0 && num%stride == 0 {
				if it := num / stride; it < inLen {
					tapIt[base+k] = it
					continue
				}
			}
			tapIt[base+k] = -1
		}
	}
	parallelForWork(batch*outLen, outC*inC, func(startRow, endRow int) {
		for row := startRow; row < endRow; row++ {
			n, ot := row/outLen, row%outLen
			dst := out[row*outC : (row+1)*outC]
			if bd != nil {
				copy(dst, bd)
			} else {
				clear(dst)
			}
			tBase := ot * kernel
			for k := 0; k < kernel; k++ {
				it := tapIt[tBase+k]
				if it < 0 {
					continue
				}
				xRow := xd[(n*inLen+it)*inC : (n*inLen+it+1)*inC]
				wBase := k * outC * inC
				for oc := 0; oc < outC; oc++ {
					wRow := wp[wBase+oc*inC : wBase+(oc+1)*inC]
					dst[oc] += convTransposeDot(xRow, wRow)
				}
			}
		}
	})
	parents := []*Tensor{x, w}
	if b != nil {
		parents = append(parents, b)
	}
	r := result(out, outShape, parents, func(g []float32) {
		if dx := x.ensureGradCPU(); dx != nil {
			kStart := make([]int, inLen)
			kEnd := make([]int, inLen)
			for it := 0; it < inLen; it++ {
				lo := padding - it*stride
				if lo < 0 {
					lo = 0
				}
				hi := outLen - 1 + padding - it*stride
				if hi >= kernel {
					hi = kernel - 1
				}
				kStart[it], kEnd[it] = lo, hi
			}
			parallelForWork(batch*inLen, kernel*inC*outC, func(startRow, endRow int) {
				for row := startRow; row < endRow; row++ {
					n, it := row/inLen, row%inLen
					dst := dx[row*inC : (row+1)*inC]
					for k := kStart[it]; k <= kEnd[it]; k++ {
						ot := it*stride - padding + k
						gRow := g[(n*outLen+ot)*outC : (n*outLen+ot+1)*outC]
						wBase := k * outC * inC
						for oc := 0; oc < outC; oc++ {
							wRow := wp[wBase+oc*inC : wBase+(oc+1)*inC]
							convTransposeAxpy(dst, wRow, gRow[oc])
						}
					}
				}
			})
		}
		if w.RequiresGrad {
			itStart := make([]int, kernel)
			itEnd := make([]int, kernel)
			for k := 0; k < kernel; k++ {
				lo := padding - k
				start := 0
				if lo > 0 {
					start = (lo + stride - 1) / stride
				}
				hi := outLen - 1 + padding - k
				end := inLen
				if hi < 0 {
					end = 0
				} else if e := hi/stride + 1; e < end {
					end = e
				}
				if start > end {
					start = end
				}
				itStart[k], itEnd[k] = start, end
			}
			dwp := cpuAllocUninit(kernel * outC * inC)
			parallelForWork(kernel*outC, batch*inLen*inC, func(startPair, endPair int) {
				for pair := startPair; pair < endPair; pair++ {
					k := pair / outC
					oc := pair % outC
					dst := dwp[(k*outC+oc)*inC : (k*outC+oc+1)*inC]
					clear(dst)
					it0, it1 := itStart[k], itEnd[k]
					for n := 0; n < batch; n++ {
						for it := it0; it < it1; it++ {
							ot := it*stride - padding + k
							gv := g[(n*outLen+ot)*outC+oc]
							xRow := xd[(n*inLen+it)*inC : (n*inLen+it+1)*inC]
							convTransposeAxpy(dst, xRow, gv)
						}
					}
				}
			})
			dw := cpuAllocUninit(len(w.Data))
			for ic := 0; ic < inC; ic++ {
				for oc := 0; oc < outC; oc++ {
					dst := dw[(ic*outC+oc)*kernel : (ic*outC+oc+1)*kernel]
					for k := 0; k < kernel; k++ {
						dst[k] = dwp[(k*outC+oc)*inC+ic]
					}
				}
			}
			cpuRelease(dwp)
			w.addGradPooled(dw)
		}
		if b != nil && b.RequiresGrad {
			db := b.ensureGradCPU()
			var mu sync.Mutex
			parallelForWork(batch*outLen, outC, func(startRow, endRow int) {
				if startRow == 0 && endRow == batch*outLen {
					for row := 0; row < batch*outLen; row++ {
						avxAddAccum(db, g[row*outC:(row+1)*outC])
					}
					return
				}
				local := cpuAlloc(outC)
				defer cpuRelease(local)
				for row := startRow; row < endRow; row++ {
					avxAddAccum(local, g[row*outC:(row+1)*outC])
				}
				mu.Lock()
				avxAddAccum(db, local)
				mu.Unlock()
			})
		}
	})
	if r.RequiresGrad {
		r.auxCPU = [][]float32{wp}
	} else {
		cpuRelease(wp)
	}
	return r
}
