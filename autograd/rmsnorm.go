package autograd

import (
	"math"
	"sync"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/tensor"
)

// RMSNormLast normalizes the final axis and applies a learned channel weight.
func RMSNormLast(x, weight *Tensor, eps float32) *Tensor {
	if inferenceDevice(x.Device) {
		backend, context := inferenceOperands(x, weight)
		if len(x.Shape) == 0 || len(weight.Shape) != 1 || weight.Shape[0] != x.Shape[len(x.Shape)-1] || eps <= 0 || x.Device != weight.Device {
			panic("autograd: invalid RMSNorm shape, device, or epsilon")
		}
		if rms, ok := backend.(gpu.RMSNormBackend); ok {
			cols := x.Shape[len(x.Shape)-1]
			rows := x.Numel() / cols
			xb, releaseX := inferenceBuffer(backend, inferenceView(x))
			defer releaseX()
			wb, releaseW := inferenceBuffer(backend, inferenceView(weight))
			defer releaseW()
			out, err := backend.Alloc(x.Numel())
			if err != nil {
				panic(err)
			}
			defer func() {
				if r := recover(); r != nil {
					out.Close()
					panic(r)
				}
			}()
			if err := rms.RMSNormLast(out, xb, wb, rows, cols, eps); err != nil {
				panic(err)
			}
			return inferenceResult(out, x.Shape, context, x, weight)
		}
	} else {
		dispatchBackend("rms_norm_last", x.Device)
		same(x, weight)
	}
	if len(x.Shape) == 0 || len(weight.Shape) != 1 || weight.Shape[0] != x.Shape[len(x.Shape)-1] || eps <= 0 || x.Device != weight.Device {
		panic("autograd: invalid RMSNorm shape, device, or epsilon")
	}
	if x.Device == tensor.CPU {
		return cpuRMSNormLast(x.Contiguous(), weight.Contiguous(), eps)
	}
	if x.Device == tensor.CUDA {
		return gpuRMSNormLast(x.Contiguous(), weight.Contiguous(), eps)
	}
	var owned []*Tensor
	keep := func(t *Tensor) *Tensor { owned = append(owned, t); return t }
	defer func() {
		if r := recover(); r != nil {
			for i := len(owned) - 1; i >= 0; i-- {
				owned[i].Close()
			}
			panic(r)
		}
	}()
	sq := keep(Mul(x, x))
	meanSquare := keep(Mean(sq, len(x.Shape)-1))
	shifted := keep(AddScalar(meanSquare, eps))
	logged := keep(Log(shifted))
	scaled := keep(MulScalar(logged, -0.5))
	inv := keep(Exp(scaled))
	shape := append(append([]int(nil), meanSquare.Shape...), 1)
	invView := keep(Reshape(inv, shape...))
	normed := keep(Mul(x, invView))
	return Mul(normed, weight)
}

func cpuRMSNormLast(x, weight *Tensor, eps float32) *Tensor {
	c := x.Shape[len(x.Shape)-1]
	if c == 0 || x.Numel() == 0 {
		return result(cpuAlloc(0), append([]int(nil), x.Shape...), []*Tensor{x, weight}, func([]float32) {
			x.ensureGradCPU()
			weight.ensureGradCPU()
		})
	}
	rows := x.Numel() / c
	out := cpuAllocUninit(x.Numel())
	invs := cpuAllocUninit(rows)
	xd, wd := x.Data, weight.Data
	invC := 1 / float32(c)
	parallelForWork(rows, c, func(startRow, endRow int) {
		for row := startRow; row < endRow; row++ {
			base := row * c
			xr := xd[base : base+c]
			yr := out[base : base+c]
			var sq float32
			j := 0
			if useCPUAVX2 && c >= 8 {
				sq = dotAVX(&xr[0], &xr[0], c)
				j = c &^ 7
			}
			for ; j < c; j++ {
				sq += xr[j] * xr[j]
			}
			inv := float32(1 / math.Sqrt(float64(sq*invC+eps)))
			invs[row] = inv
			j = 0
			if useCPUAVX2 && c >= 8 {
				rmsNormFwdAVX(&yr[0], &xr[0], &wd[0], c, inv)
				j = c &^ 7
			}
			for ; j < c; j++ {
				yr[j] = xr[j] * inv * wd[j]
			}
		}
	})
	r := result(out, append([]int(nil), x.Shape...), []*Tensor{x, weight}, func(g []float32) {
		dx := x.ensureGradCPU()
		dw := weight.ensureGradCPU()
		var mu sync.Mutex
		parallelForWork(rows, c, func(startRow, endRow int) {
			var localW []float32
			if dw != nil {
				localW = cpuAlloc(c)
				defer cpuRelease(localW)
			}
			for row := startRow; row < endRow; row++ {
				base := row * c
				xr := xd[base : base+c]
				gr := g[base : base+c]
				inv := invs[row]
				var dot float32
				j := 0
				if useCPUAVX2 && c >= 8 {
					var lpW *float32
					if localW != nil {
						lpW = &localW[0]
					}
					dot = rmsNormBwdStatsAVX(&xr[0], &gr[0], &wd[0], lpW, c, inv)
					j = c &^ 7
				}
				for ; j < c; j++ {
					gw := gr[j] * wd[j]
					dot += gw * xr[j]
					if localW != nil {
						localW[j] += gr[j] * xr[j] * inv
					}
				}
				if dx != nil {
					dr := dx[base : base+c]
					coeff := dot * inv * inv * inv * invC
					j := 0
					if useCPUAVX2 && c >= 8 {
						rmsNormBwdDxAVX(&dr[0], &xr[0], &gr[0], &wd[0], c, inv, coeff)
						j = c &^ 7
					}
					for ; j < c; j++ {
						dr[j] += gr[j]*wd[j]*inv - xr[j]*coeff
					}
				}
			}
			if localW != nil {
				mu.Lock()
				avxAddAccum(dw, localW)
				mu.Unlock()
			}
		})
	})
	if r.RequiresGrad {
		r.auxCPU = [][]float32{invs}
	} else {
		cpuRelease(invs)
	}
	return r
}

func gpuRMSNormLast(x, weight *Tensor, eps float32) *Tensor {
	c := x.Shape[len(x.Shape)-1]
	rows := x.Numel() / c
	out, invs := mustAlloc(x.Numel()), mustAlloc(rows)
	xp, wp, yp, ip := ptr(x.buf), ptr(weight.buf), ptr(out), ptr(invs)
	r32, c32 := int32(rows), int32(c)
	launch("rmsnorm_f", rows*32, unsafe.Pointer(&xp), unsafe.Pointer(&wp), unsafe.Pointer(&yp), unsafe.Pointer(&ip), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&eps))
	res := resultGPU(out, x.Shape, []*Tensor{x, weight}, func(g *cuda.Buffer) {
		gp := ptr(g)
		dx, dw := ptr(x.ensureGradGPU()), ptr(weight.ensureGradGPU())
		launch("rmsnorm_b", rows*32, unsafe.Pointer(&xp), unsafe.Pointer(&wp), unsafe.Pointer(&gp), unsafe.Pointer(&ip), unsafe.Pointer(&dx), unsafe.Pointer(&dw), unsafe.Pointer(&r32), unsafe.Pointer(&c32))
	})
	if res.RequiresGrad {
		res.aux = []*cuda.Buffer{invs}
	} else {
		invs.Free()
	}
	return res
}
