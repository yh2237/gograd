package autograd

import (
	"sync"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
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
	parallelForWork(batch*outLen, outC*inC, func(startRow, endRow int) {
		for row := startRow; row < endRow; row++ {
			n := row / outLen
			ot := row % outLen
			oBase := row * outC
			for oc := 0; oc < outC; oc++ {
				var sum float32
				if bd != nil {
					sum = bd[oc]
				}
				for k := 0; k < kernel; k++ {
					num := ot + padding - k
					if num < 0 || num%stride != 0 {
						continue
					}
					it := num / stride
					if it >= inLen {
						continue
					}
					xBase := (n*inLen + it) * inC
					for ic := 0; ic < inC; ic++ {
						sum += xd[xBase+ic] * wd[(ic*outC+oc)*kernel+k]
					}
				}
				out[oBase+oc] = sum
			}
		}
	})
	parents := []*Tensor{x, w}
	if b != nil {
		parents = append(parents, b)
	}
	return result(out, outShape, parents, func(g []float32) {
		if dx := x.ensureGradCPU(); dx != nil {
			parallelForWork(batch*inLen, inC*outC, func(startRow, endRow int) {
				for row := startRow; row < endRow; row++ {
					n := row / inLen
					it := row % inLen
					xBase := row * inC
					for ic := 0; ic < inC; ic++ {
						var sum float32
						for k := 0; k < kernel; k++ {
							ot := it*stride - padding + k
							if ot < 0 || ot >= outLen {
								continue
							}
							gBase := (n*outLen + ot) * outC
							for oc := 0; oc < outC; oc++ {
								sum += g[gBase+oc] * wd[(ic*outC+oc)*kernel+k]
							}
						}
						dx[xBase+ic] += sum
					}
				}
			})
		}
		if dw := w.ensureGradCPU(); dw != nil {
			parallelForWork(inC*outC, kernel*batch*inLen, func(startPair, endPair int) {
				for pair := startPair; pair < endPair; pair++ {
					ic := pair / outC
					oc := pair % outC
					wBase := pair * kernel
					for k := 0; k < kernel; k++ {
						var sum float32
						for n := 0; n < batch; n++ {
							for it := 0; it < inLen; it++ {
								ot := it*stride - padding + k
								if ot < 0 || ot >= outLen {
									continue
								}
								sum += xd[(n*inLen+it)*inC+ic] * g[(n*outLen+ot)*outC+oc]
							}
						}
						dw[wBase+k] += sum
					}
				}
			})
		}
		if b != nil {
			if db := b.ensureGradCPU(); db != nil {
				var mu sync.Mutex
				parallelForWork(batch*outLen, outC, func(startRow, endRow int) {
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
}
