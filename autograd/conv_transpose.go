package autograd

import (
	"sync"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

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
	wT := cpuAllocUninit(inC * kernel * outC)
	parallelForWork(inC, kernel*outC, func(startIC, endIC int) {
		for ic := startIC; ic < endIC; ic++ {
			srcBase := ic * outC * kernel
			dstBase := ic * kernel * outC
			for k := 0; k < kernel; k++ {
				dst := wT[dstBase+k*outC : dstBase+(k+1)*outC]
				for oc := 0; oc < outC; oc++ {
					dst[oc] = wd[srcBase+oc*kernel+k]
				}
			}
		}
	})
	rows := batch * inLen
	depth := kernel * outC
	cols := cpuAllocUninit(rows * depth)
	tensor.SGEMMOp(cols, xd, wT, rows, depth, inC, false, false)
	tapIt := make([]int, outLen*kernel)
	for ot := 0; ot < outLen; ot++ {
		for k := 0; k < kernel; k++ {
			num := ot + padding - k
			if num >= 0 && num%stride == 0 {
				if it := num / stride; it < inLen {
					tapIt[ot*kernel+k] = it
					continue
				}
			}
			tapIt[ot*kernel+k] = -1
		}
	}
	parallelForWork(batch*outLen, depth, func(startRow, endRow int) {
		for row := startRow; row < endRow; row++ {
			n, ot := row/outLen, row%outLen
			dst := out[row*outC : (row+1)*outC]
			if bd != nil {
				copy(dst, bd)
			} else {
				clear(dst)
			}
			base := n * inLen * depth
			for k := 0; k < kernel; k++ {
				it := tapIt[ot*kernel+k]
				if it < 0 {
					continue
				}
				src := cols[base+it*depth+k*outC : base+it*depth+(k+1)*outC]
				avxAddAccum(dst, src)
			}
		}
	})
	cpuRelease(cols)

	parents := []*Tensor{x, w}
	if b != nil {
		parents = append(parents, b)
	}
	r := result(out, outShape, parents, func(g []float32) {
		if x.RequiresGrad || w.RequiresGrad {
			dCols := cpuAllocUninit(rows * depth)
			parallelForWork(rows, depth, func(startRow, endRow int) {
				for row := startRow; row < endRow; row++ {
					n, it := row/inLen, row%inLen
					dst := dCols[row*depth : (row+1)*depth]
					otBase := it*stride - padding
					for k := 0; k < kernel; k++ {
						dstK := dst[k*outC : (k+1)*outC]
						ot := otBase + k
						if uint(ot) < uint(outLen) {
							copy(dstK, g[(n*outLen+ot)*outC:(n*outLen+ot+1)*outC])
						} else {
							clear(dstK)
						}
					}
				}
			})
			if x.RequiresGrad {
				dx := cpuAllocUninit(len(x.Data))
				tensor.SGEMMOp(dx, dCols, wT, rows, inC, depth, false, true)
				x.addGradPooled(dx)
			}
			if w.RequiresGrad {
				dwT := cpuAllocUninit(inC * depth)
				tensor.SGEMMOp(dwT, xd, dCols, inC, depth, rows, true, false)
				dw := cpuAllocUninit(len(w.Data))
				for ic := 0; ic < inC; ic++ {
					srcBase := ic * depth
					for oc := 0; oc < outC; oc++ {
						dst := dw[(ic*outC+oc)*kernel : (ic*outC+oc+1)*kernel]
						for k := 0; k < kernel; k++ {
							dst[k] = dwT[srcBase+k*outC+oc]
						}
					}
				}
				cpuRelease(dwT)
				w.addGradPooled(dw)
			}
			cpuRelease(dCols)
		}
		if b != nil && b.RequiresGrad {
			db := b.ensureGradCPU()
			if db != nil {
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
		}
	})
	if r.RequiresGrad && x.RequiresGrad {
		r.auxCPU = [][]float32{wT}
	} else {
		cpuRelease(wT)
	}
	return r
}
