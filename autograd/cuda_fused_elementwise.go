package autograd

import (
	"math"
	"slices"
	"sync"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func cpuBiasGELU(x, b *Tensor) *Tensor {
	same(x, b)
	if len(x.Shape) == 0 || len(b.Shape) != 1 || b.Numel() != x.Shape[len(x.Shape)-1] {
		return GELU(Add(x, b), false)
	}
	x, b = x.Contiguous(), b.Contiguous()
	c := x.Shape[len(x.Shape)-1]
	n := x.Numel()
	out := cpuAllocUninit(n)
	if n > 0 && c > 0 {
		rows := n / c
		xd, bd := x.Data, b.Data
		parallelForWork(rows, c, func(startRow, endRow int) {
			for row := startRow; row < endRow; row++ {
				base := row * c
				xr, yr := xd[base:base+c], out[base:base+c]
				j := 0
				if useCPUAVX2 && c >= 8 {
					addAVX(&yr[0], &xr[0], &bd[0], c)
					geluFwdAVX(&yr[0], &yr[0], c)
					j = c &^ 7
				}
				for ; j < c; j++ {
					v := xr[j] + bd[j]
					if v > 10 {
						yr[j] = v
					} else if v < -10 {
						yr[j] = 0
					} else {
						yr[j] = 0.5 * v * (1 + erfApprox32(v*float32(1/math.Sqrt2)))
					}
				}
			}
		})
	}
	return result(out, append([]int(nil), x.Shape...), []*Tensor{x, b}, func(g []float32) {
		dx := x.ensureGradCPU()
		db := b.ensureGradCPU()
		if (dx == nil && db == nil) || n == 0 || c == 0 {
			return
		}
		rows := n / c
		xd, bd := x.Data, b.Data
		var mu sync.Mutex
		parallelForWork(rows, c, func(startRow, endRow int) {
			tmp := cpuAllocUninit(c)
			defer cpuRelease(tmp)
			var localG, localB []float32
			if dx != nil && db != nil {
				localG = cpuAllocUninit(c)
				defer cpuRelease(localG)
			}
			if db != nil {
				localB = cpuAlloc(c)
				defer cpuRelease(localB)
			}
			for row := startRow; row < endRow; row++ {
				base := row * c
				xr, gr := xd[base:base+c], g[base:base+c]
				j := 0
				if useCPUAVX2 && c >= 8 {
					addAVX(&tmp[0], &xr[0], &bd[0], c)
					j = c &^ 7
				}
				for ; j < c; j++ {
					tmp[j] = xr[j] + bd[j]
				}
				if localG != nil {
					clear(localG)
					j = 0
					if useCPUAVX2 && c >= 8 {
						geluBwdAVX(&localG[0], &tmp[0], &gr[0], c)
						j = c &^ 7
					}
					for ; j < c; j++ {
						v := float64(tmp[j])
						cdf := 0.5 * (1 + math.Erf(v/math.Sqrt2))
						pdf := invSqrt2Pi * math.Exp(-0.5*v*v)
						localG[j] = gr[j] * float32(cdf+v*pdf)
					}
					avxAddAccum(dx[base:base+c], localG)
					avxAddAccum(localB, localG)
				} else if dx != nil {
					dr := dx[base : base+c]
					j = 0
					if useCPUAVX2 && c >= 8 {
						geluBwdAVX(&dr[0], &tmp[0], &gr[0], c)
						j = c &^ 7
					}
					for ; j < c; j++ {
						v := float64(tmp[j])
						cdf := 0.5 * (1 + math.Erf(v/math.Sqrt2))
						pdf := invSqrt2Pi * math.Exp(-0.5*v*v)
						dr[j] += gr[j] * float32(cdf+v*pdf)
					}
				} else {
					j = 0
					if useCPUAVX2 && c >= 8 {
						geluBwdAVX(&localB[0], &tmp[0], &gr[0], c)
						j = c &^ 7
					}
					for ; j < c; j++ {
						v := float64(tmp[j])
						cdf := 0.5 * (1 + math.Erf(v/math.Sqrt2))
						pdf := invSqrt2Pi * math.Exp(-0.5*v*v)
						localB[j] += gr[j] * float32(cdf+v*pdf)
					}
				}
			}
			if localB != nil {
				mu.Lock()
				avxAddAccum(db, localB)
				mu.Unlock()
			}
		})
	})
}

func cpuBiasResidual(x, b, residual *Tensor) *Tensor {
	same(x, b, residual)
	if len(x.Shape) == 0 || len(b.Shape) != 1 || b.Numel() != x.Shape[len(x.Shape)-1] || !slices.Equal(x.Shape, residual.Shape) {
		return Add(Add(x, b), residual)
	}
	x, b, residual = x.Contiguous(), b.Contiguous(), residual.Contiguous()
	c := x.Shape[len(x.Shape)-1]
	n := x.Numel()
	out := cpuAllocUninit(n)
	if n > 0 && c > 0 {
		rows := n / c
		xd, bd, rd := x.Data, b.Data, residual.Data
		parallelForWork(rows, c, func(startRow, endRow int) {
			for row := startRow; row < endRow; row++ {
				base := row * c
				xr, rr, yr := xd[base:base+c], rd[base:base+c], out[base:base+c]
				j := 0
				if useCPUAVX2 && c >= 8 {
					biasResidualFwdAVX(&yr[0], &xr[0], &bd[0], &rr[0], c)
					j = c &^ 7
				}
				for ; j < c; j++ {
					yr[j] = xr[j] + bd[j] + rr[j]
				}
			}
		})
	}
	return result(out, append([]int(nil), x.Shape...), []*Tensor{x, b, residual}, func(g []float32) {
		if x.RequiresGrad {
			x.addGrad(g)
		}
		if residual.RequiresGrad {
			residual.addGrad(g)
		}
		db := b.ensureGradCPU()
		if db == nil || n == 0 || c == 0 {
			return
		}
		rows := n / c
		var mu sync.Mutex
		parallelForWork(rows, c, func(startRow, endRow int) {
			localB := cpuAlloc(c)
			defer cpuRelease(localB)
			for row := startRow; row < endRow; row++ {
				base := row * c
				avxAddAccum(localB, g[base:base+c])
			}
			mu.Lock()
			avxAddAccum(db, localB)
			mu.Unlock()
		})
	})
}

func BiasGELU(x, b *Tensor) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceBiasGELU(x, b)
	}
	if !dispatchBackend("bias_gelu", x.Device) {
		if x.Device == tensor.CPU {
			return cpuBiasGELU(x, b)
		}
		return GELU(Add(x, b), false)
	}
	same(x, b)
	options := executionOptions(x, b)
	x, b = x.Contiguous(), b.Contiguous()
	c := x.Shape[len(x.Shape)-1]
	if len(b.Shape) != 1 || b.Numel() != c {
		panic("autograd: bias GELU shape")
	}
	n := int32(x.Numel())
	channels := int32(c)
	out := mustAlloc(int(n))
	var shadow *cuda.Buffer
	if options.BF16Autocast {
		shadow = allocBF16(int(n))
	}
	xp, bp, yp := ptr(x.buf), ptr(b.buf), ptr(out)
	if options.BF16Autocast {
		sh := ptr(shadow)
		launch("bias_gelu_bf16_f", int(n), unsafe.Pointer(&xp), unsafe.Pointer(&bp), unsafe.Pointer(&yp), unsafe.Pointer(&sh), unsafe.Pointer(&n), unsafe.Pointer(&channels))
	} else {
		launch("bias_gelu_f", int(n), unsafe.Pointer(&xp), unsafe.Pointer(&bp), unsafe.Pointer(&yp), unsafe.Pointer(&n), unsafe.Pointer(&channels))
	}
	res := resultGPU(out, x.Shape, []*Tensor{x, b}, func(g *cuda.Buffer) {
		gp := ptr(g)
		dx, db := ptr(x.ensureGradGPU()), ptr(b.ensureGradGPU())
		rows := int(n) / c
		if rows > 0 && c > 0 {
			r32 := int32(rows)
			gy := min((rows+7)/8, 64)
			timedGPU("bias_gelu_b", func() error {
				return graphKernel("bias_gelu_b_2d").Launch([3]int{(c + 31) / 32, gy, 1}, [3]int{32, 8, 1}, 0, nil, []unsafe.Pointer{
					unsafe.Pointer(&xp), unsafe.Pointer(&bp), unsafe.Pointer(&gp), unsafe.Pointer(&dx), unsafe.Pointer(&db), unsafe.Pointer(&r32), unsafe.Pointer(&channels),
				})
			})
			return
		}
		launch("bias_gelu_b", int(n), unsafe.Pointer(&xp), unsafe.Pointer(&bp), unsafe.Pointer(&gp), unsafe.Pointer(&dx), unsafe.Pointer(&db), unsafe.Pointer(&n), unsafe.Pointer(&channels))
	})
	res.setBF16(shadow)
	return res
}

func BiasResidual(x, b, residual *Tensor) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceBiasResidual(x, b, residual)
	}
	if !dispatchBackend("bias_residual", x.Device) {
		if x.Device == tensor.CPU {
			return cpuBiasResidual(x, b, residual)
		}
		return Add(Add(x, b), residual)
	}
	same(x, b, residual)
	options := executionOptions(x, b, residual)
	x, b, residual = x.Contiguous(), b.Contiguous(), residual.Contiguous()
	c := x.Shape[len(x.Shape)-1]
	if len(b.Shape) != 1 || b.Numel() != c || len(x.Shape) != len(residual.Shape) {
		panic("autograd: bias residual shape")
	}
	for i, d := range x.Shape {
		if residual.Shape[i] != d {
			panic("autograd: bias residual shape")
		}
	}
	n, channels := int32(x.Numel()), int32(c)
	out := mustAlloc(int(n))
	var shadow *cuda.Buffer
	if options.BF16Autocast {
		shadow = allocBF16(int(n))
	}
	xp, bp, rp, yp := ptr(x.buf), ptr(b.buf), ptr(residual.buf), ptr(out)
	if options.BF16Autocast {
		sh := ptr(shadow)
		launch("bias_residual_bf16_f", int(n), unsafe.Pointer(&xp), unsafe.Pointer(&bp), unsafe.Pointer(&rp), unsafe.Pointer(&yp), unsafe.Pointer(&sh), unsafe.Pointer(&n), unsafe.Pointer(&channels))
	} else {
		launch("bias_residual_f", int(n), unsafe.Pointer(&xp), unsafe.Pointer(&bp), unsafe.Pointer(&rp), unsafe.Pointer(&yp), unsafe.Pointer(&n), unsafe.Pointer(&channels))
	}
	res := resultGPU(out, x.Shape, []*Tensor{x, b, residual}, func(g *cuda.Buffer) {
		gp := ptr(g)
		dx, db, dr := ptr(x.ensureGradGPU()), ptr(b.ensureGradGPU()), ptr(residual.ensureGradGPU())
		rows := int(n) / c
		if rows > 0 && c > 0 {
			r32 := int32(rows)
			gy := min((rows+7)/8, 64)
			timedGPU("bias_residual_b", func() error {
				return graphKernel("bias_residual_b_2d").Launch([3]int{(c + 31) / 32, gy, 1}, [3]int{32, 8, 1}, 0, nil, []unsafe.Pointer{
					unsafe.Pointer(&gp), unsafe.Pointer(&dx), unsafe.Pointer(&db), unsafe.Pointer(&dr), unsafe.Pointer(&r32), unsafe.Pointer(&channels),
				})
			})
			return
		}
		launch("bias_residual_b", int(n), unsafe.Pointer(&gp), unsafe.Pointer(&dx), unsafe.Pointer(&db), unsafe.Pointer(&dr), unsafe.Pointer(&n), unsafe.Pointer(&channels))
	})
	res.setBF16(shadow)
	return res
}
