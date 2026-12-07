package autograd

import (
	"math"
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

// Interpolate1d resizes [batch, channels, length] using "nearest" or "linear".
func Interpolate1d(x *Tensor, outLen int, mode string, alignCorners bool) *Tensor {
	useCUDA := dispatchBackend("interpolate1d", x.Device)
	x = x.Contiguous()
	if len(x.Shape) != 3 || outLen < 1 || (mode != "nearest" && mode != "linear") {
		panic("autograd: invalid Interpolate1d arguments")
	}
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
	parallelForWork(bc, outLen, func(start, end int) {
		for row := start; row < end; row++ {
			inBase, outBase := row*inLen, row*outLen
			for j := 0; j < outLen; j++ {
				if !linear {
					src := (j * inLen) / outLen
					if src >= inLen {
						src = inLen - 1
					}
					out[outBase+j] = xd[inBase+src]
				} else {
					i0, i1, w1 := interpCoord(j, inLen, outLen, alignCorners)
					out[outBase+j] = xd[inBase+i0]*(1-w1) + xd[inBase+i1]*w1
				}
			}
		}
	})
	return result(out, outShape, []*Tensor{x}, func(g []float32) {
		dx := x.ensureGradCPU()
		if dx == nil {
			return
		}
		parallelForWork(bc, outLen, func(start, end int) {
			for row := start; row < end; row++ {
				inBase, outBase := row*inLen, row*outLen
				for j := 0; j < outLen; j++ {
					gv := g[outBase+j]
					if !linear {
						src := (j * inLen) / outLen
						if src >= inLen {
							src = inLen - 1
						}
						dx[inBase+src] += gv
					} else {
						i0, i1, w1 := interpCoord(j, inLen, outLen, alignCorners)
						dx[inBase+i0] += gv * (1 - w1)
						dx[inBase+i1] += gv * w1
					}
				}
			}
		})
	})
}

// Interpolate2d resizes [batch, channels, h, w] using "nearest" or "bilinear".
func Interpolate2d(x *Tensor, outH, outW int, mode string, alignCorners bool) *Tensor {
	useCUDA := dispatchBackend("interpolate2d", x.Device)
	x = x.Contiguous()
	if len(x.Shape) != 4 || outH < 1 || outW < 1 || (mode != "nearest" && mode != "bilinear") {
		panic("autograd: invalid Interpolate2d arguments")
	}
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
	parallelForWork(bc, outH*outW, func(start, end int) {
		for plane := start; plane < end; plane++ {
			inBase, outBase := plane*inH*inW, plane*outH*outW
			for oh := 0; oh < outH; oh++ {
				if !bilinear {
					sh := min((oh*inH)/outH, inH-1)
					for ow := 0; ow < outW; ow++ {
						sw := min((ow*inW)/outW, inW-1)
						out[outBase+oh*outW+ow] = xd[inBase+sh*inW+sw]
					}
					continue
				}
				h0, h1, wy := interpCoord(oh, inH, outH, alignCorners)
				wy0 := 1 - wy
				for ow := 0; ow < outW; ow++ {
					w0, w1, wx := interpCoord(ow, inW, outW, alignCorners)
					wx0 := 1 - wx
					v := xd[inBase+h0*inW+w0]*(wy0*wx0) +
						xd[inBase+h0*inW+w1]*(wy0*wx) +
						xd[inBase+h1*inW+w0]*(wy*wx0) +
						xd[inBase+h1*inW+w1]*(wy*wx)
					out[outBase+oh*outW+ow] = v
				}
			}
		}
	})
	return result(out, outShape, []*Tensor{x}, func(g []float32) {
		dx := x.ensureGradCPU()
		if dx == nil {
			return
		}
		parallelForWork(bc, outH*outW, func(start, end int) {
			for plane := start; plane < end; plane++ {
				inBase, outBase := plane*inH*inW, plane*outH*outW
				for oh := 0; oh < outH; oh++ {
					if !bilinear {
						sh := min((oh*inH)/outH, inH-1)
						for ow := 0; ow < outW; ow++ {
							sw := min((ow*inW)/outW, inW-1)
							dx[inBase+sh*inW+sw] += g[outBase+oh*outW+ow]
						}
						continue
					}
					h0, h1, wy := interpCoord(oh, inH, outH, alignCorners)
					wy0 := 1 - wy
					for ow := 0; ow < outW; ow++ {
						w0, w1, wx := interpCoord(ow, inW, outW, alignCorners)
						wx0 := 1 - wx
						gv := g[outBase+oh*outW+ow]
						dx[inBase+h0*inW+w0] += gv * (wy0 * wx0)
						dx[inBase+h0*inW+w1] += gv * (wy0 * wx)
						dx[inBase+h1*inW+w0] += gv * (wy * wx0)
						dx[inBase+h1*inW+w1] += gv * (wy * wx)
					}
				}
			}
		})
	})
}
