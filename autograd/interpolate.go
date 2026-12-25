package autograd

import (
	"math"
	"sync"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
)

func interpCoord(dst, inSize, outSize int, alignCorners bool) (i0, i1 int, w1 float32) {
	if outSize == 1 || inSize == 1 {
		return 0, 0, 0
	}
	var src float64
	if alignCorners {
		src = float64(dst) * float64(inSize-1) / float64(outSize-1)
	} else {
		src = (float64(dst)+0.5)*float64(inSize)/float64(outSize) - 0.5
	}
	if src < 0 {
		src = 0
	}
	if src > float64(inSize-1) {
		src = float64(inSize - 1)
	}
	lo := int(math.Floor(src))
	hi := lo + 1
	if hi >= inSize {
		hi = inSize - 1
	}
	return lo, hi, float32(src - float64(lo))
}

type interpPlan1d struct {
	i0, i1 []int
	w0, w1 []float32
}

type interpPlanKey struct {
	inSize, outSize int
	linear          bool
	alignCorners    bool
}

var (
	interpPlanMu    sync.RWMutex
	interpPlanCache = make(map[interpPlanKey]interpPlan1d)
)

func getInterpPlan1d(inSize, outSize int, linear, alignCorners bool) interpPlan1d {
	key := interpPlanKey{inSize: inSize, outSize: outSize, linear: linear, alignCorners: alignCorners}
	interpPlanMu.RLock()
	plan, ok := interpPlanCache[key]
	interpPlanMu.RUnlock()
	if ok {
		return plan
	}
	plan = newInterpPlan1d(inSize, outSize, linear, alignCorners)
	interpPlanMu.Lock()
	if existing, ok := interpPlanCache[key]; ok {
		plan = existing
	} else {
		if len(interpPlanCache) >= 256 {
			clear(interpPlanCache)
		}
		interpPlanCache[key] = plan
	}
	interpPlanMu.Unlock()
	return plan
}

func newInterpPlan1d(inSize, outSize int, linear, alignCorners bool) interpPlan1d {
	plan := interpPlan1d{i0: make([]int, outSize)}
	if linear {
		plan.i1 = make([]int, outSize)
		plan.w0 = make([]float32, outSize)
		plan.w1 = make([]float32, outSize)
		for j := 0; j < outSize; j++ {
			i0, i1, w1 := interpCoord(j, inSize, outSize, alignCorners)
			plan.i0[j], plan.i1[j] = i0, i1
			plan.w1[j], plan.w0[j] = w1, 1-w1
		}
	} else {
		for j := 0; j < outSize; j++ {
			src := (j * inSize) / outSize
			if src >= inSize {
				src = inSize - 1
			}
			plan.i0[j] = src
		}
	}
	return plan
}

// Interpolate1d resizes [batch, channels, length] using "nearest" or "linear".
func Interpolate1d(x *Tensor, outLen int, mode string, alignCorners bool) *Tensor {
	useCUDA := dispatchBackend("interpolate1d", x.Device)
	if len(x.Shape) != 3 || x.Shape[2] < 1 || outLen < 1 || (mode != "nearest" && mode != "linear") {
		panic("autograd: invalid Interpolate1d arguments")
	}
	x = x.Contiguous()
	bc, inLen := x.Shape[0]*x.Shape[1], x.Shape[2]
	outShape := []int{x.Shape[0], x.Shape[1], outLen}
	linear := mode == "linear"
	if useCUDA {
		out := mustAlloc(bc * outLen)
		xp, yp := ptr(x.buf), ptr(out)
		bc32, il32, ol32 := int32(bc), int32(inLen), int32(outLen)
		var lin32, ac32 int32
		if linear {
			lin32 = 1
		}
		if alignCorners {
			ac32 = 1
		}
		launch("interp1d_f", bc*outLen, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&bc32), unsafe.Pointer(&il32), unsafe.Pointer(&ol32), unsafe.Pointer(&lin32), unsafe.Pointer(&ac32))
		return resultGPU(out, outShape, []*Tensor{x}, func(g *cuda.Buffer) {
			if dxBuf := x.ensureGradGPU(); dxBuf != nil {
				gp, dxp := ptr(g), ptr(dxBuf)
				launch("interp1d_b", bc*outLen, unsafe.Pointer(&gp), unsafe.Pointer(&dxp), unsafe.Pointer(&bc32), unsafe.Pointer(&il32), unsafe.Pointer(&ol32), unsafe.Pointer(&lin32), unsafe.Pointer(&ac32))
			}
		})
	}
	out := cpuAllocUninit(bc * outLen)
	xd := x.Data
	plan := getInterpPlan1d(inLen, outLen, linear, alignCorners)
	parallelForWork(bc, outLen, func(start, end int) {
		if linear {
			i0, i1, w0, w1 := plan.i0, plan.i1, plan.w0, plan.w1
			for row := start; row < end; row++ {
				inBase, outBase := row*inLen, row*outLen
				for j := 0; j < outLen; j++ {
					out[outBase+j] = xd[inBase+i0[j]]*w0[j] + xd[inBase+i1[j]]*w1[j]
				}
			}
			return
		}
		i0 := plan.i0
		for row := start; row < end; row++ {
			inBase, outBase := row*inLen, row*outLen
			for j := 0; j < outLen; j++ {
				out[outBase+j] = xd[inBase+i0[j]]
			}
		}
	})
	return result(out, outShape, []*Tensor{x}, func(g []float32) {
		dx := x.ensureGradCPU()
		if dx == nil {
			return
		}
		parallelForWork(bc, outLen, func(start, end int) {
			if linear {
				i0, i1, w0, w1 := plan.i0, plan.i1, plan.w0, plan.w1
				for row := start; row < end; row++ {
					inBase, outBase := row*inLen, row*outLen
					for j := 0; j < outLen; j++ {
						gv := g[outBase+j]
						dx[inBase+i0[j]] += gv * w0[j]
						dx[inBase+i1[j]] += gv * w1[j]
					}
				}
				return
			}
			i0 := plan.i0
			for row := start; row < end; row++ {
				inBase, outBase := row*inLen, row*outLen
				for j := 0; j < outLen; j++ {
					dx[inBase+i0[j]] += g[outBase+j]
				}
			}
		})
	})
}

// Interpolate2d resizes [batch, channels, h, w] using "nearest" or "bilinear".
func Interpolate2d(x *Tensor, outH, outW int, mode string, alignCorners bool) *Tensor {
	useCUDA := dispatchBackend("interpolate2d", x.Device)
	if len(x.Shape) != 4 || x.Shape[2] < 1 || x.Shape[3] < 1 || outH < 1 || outW < 1 || (mode != "nearest" && mode != "bilinear") {
		panic("autograd: invalid Interpolate2d arguments")
	}
	x = x.Contiguous()
	bc, inH, inW := x.Shape[0]*x.Shape[1], x.Shape[2], x.Shape[3]
	outShape := []int{x.Shape[0], x.Shape[1], outH, outW}
	bilinear := mode == "bilinear"
	if useCUDA {
		out := mustAlloc(bc * outH * outW)
		xp, yp := ptr(x.buf), ptr(out)
		bc32, ih32, iw32, oh32, ow32 := int32(bc), int32(inH), int32(inW), int32(outH), int32(outW)
		var bil32, ac32 int32
		if bilinear {
			bil32 = 1
		}
		if alignCorners {
			ac32 = 1
		}
		launch("interp2d_f", bc*outH*outW, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&bc32), unsafe.Pointer(&ih32), unsafe.Pointer(&iw32), unsafe.Pointer(&oh32), unsafe.Pointer(&ow32), unsafe.Pointer(&bil32), unsafe.Pointer(&ac32))
		return resultGPU(out, outShape, []*Tensor{x}, func(g *cuda.Buffer) {
			if dxBuf := x.ensureGradGPU(); dxBuf != nil {
				gp, dxp := ptr(g), ptr(dxBuf)
				launch("interp2d_b", bc*outH*outW, unsafe.Pointer(&gp), unsafe.Pointer(&dxp), unsafe.Pointer(&bc32), unsafe.Pointer(&ih32), unsafe.Pointer(&iw32), unsafe.Pointer(&oh32), unsafe.Pointer(&ow32), unsafe.Pointer(&bil32), unsafe.Pointer(&ac32))
			}
		})
	}
	out := cpuAllocUninit(bc * outH * outW)
	xd := x.Data
	hPlan := getInterpPlan1d(inH, outH, bilinear, alignCorners)
	wPlan := getInterpPlan1d(inW, outW, bilinear, alignCorners)
	elements := outW
	if bilinear {
		elements *= 4
	}
	parallelForWork(bc*outH, elements, func(startRow, endRow int) {
		for row := startRow; row < endRow; row++ {
			plane, oh := row/outH, row%outH
			inBase := plane * inH * inW
			outRow := (plane*outH + oh) * outW
			if !bilinear {
				inRow := inBase + hPlan.i0[oh]*inW
				for ow := 0; ow < outW; ow++ {
					out[outRow+ow] = xd[inRow+wPlan.i0[ow]]
				}
				continue
			}
			h0, h1 := hPlan.i0[oh], hPlan.i1[oh]
			wy0, wy := hPlan.w0[oh], hPlan.w1[oh]
			r0, r1 := inBase+h0*inW, inBase+h1*inW
			for ow := 0; ow < outW; ow++ {
				w0, w1 := wPlan.i0[ow], wPlan.i1[ow]
				wx0, wx := wPlan.w0[ow], wPlan.w1[ow]
				out[outRow+ow] = xd[r0+w0]*(wy0*wx0) +
					xd[r0+w1]*(wy0*wx) +
					xd[r1+w0]*(wy*wx0) +
					xd[r1+w1]*(wy*wx)
			}
		}
	})
	return result(out, outShape, []*Tensor{x}, func(g []float32) {
		dx := x.ensureGradCPU()
		if dx == nil {
			return
		}
		elements := outH * outW
		if bilinear {
			elements *= 4
		}
		parallelForWork(bc, elements, func(start, end int) {
			if !bilinear {
				i0, j0 := hPlan.i0, wPlan.i0
				for plane := start; plane < end; plane++ {
					inBase, outBase := plane*inH*inW, plane*outH*outW
					for oh := 0; oh < outH; oh++ {
						inRow := inBase + i0[oh]*inW
						outRow := outBase + oh*outW
						for ow := 0; ow < outW; ow++ {
							dx[inRow+j0[ow]] += g[outRow+ow]
						}
					}
				}
				return
			}
			for plane := start; plane < end; plane++ {
				inBase, outBase := plane*inH*inW, plane*outH*outW
				for oh := 0; oh < outH; oh++ {
					h0, h1 := hPlan.i0[oh], hPlan.i1[oh]
					wy0, wy := hPlan.w0[oh], hPlan.w1[oh]
					r0, r1 := inBase+h0*inW, inBase+h1*inW
					outRow := outBase + oh*outW
					for ow := 0; ow < outW; ow++ {
						w0, w1 := wPlan.i0[ow], wPlan.i1[ow]
						wx0, wx := wPlan.w0[ow], wPlan.w1[ow]
						gv := g[outRow+ow]
						dx[r0+w0] += gv * (wy0 * wx0)
						dx[r0+w1] += gv * (wy0 * wx)
						dx[r1+w0] += gv * (wy * wx0)
						dx[r1+w1] += gv * (wy * wx)
					}
				}
			}
		})
	})
}
