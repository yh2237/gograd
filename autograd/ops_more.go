package autograd

import "math"

func Mish(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return Mul(a, Tanh(Softplus(a)))
	}
	if dispatchBackend("mish", a.Device) {
		return Mul(a, Tanh(Softplus(a)))
	}
	return cpuMish(a)
}

func Hardswish(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return DivScalar(Mul(a, Clamp(AddScalar(a, 3), 0, 6)), 6)
	}
	if dispatchBackend("hardswish", a.Device) {
		return DivScalar(Mul(a, Clamp(AddScalar(a, 3), 0, 6)), 6)
	}
	return cpuHardswish(a)
}

func Hardsigmoid(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return DivScalar(Clamp(AddScalar(a, 3), 0, 6), 6)
	}
	if dispatchBackend("hardsigmoid", a.Device) {
		return DivScalar(Clamp(AddScalar(a, 3), 0, 6), 6)
	}
	return cpuHardsigmoid(a)
}

func mish32(x float32) float32 {
	xf := float64(x)
	sp := math.Max(xf, 0) + math.Log1p(math.Exp(-math.Abs(xf)))
	return float32(xf * math.Tanh(sp))
}

func mishGrad32(x float32) float32 {
	xf := float64(x)
	sp := math.Max(xf, 0) + math.Log1p(math.Exp(-math.Abs(xf)))
	th := math.Tanh(sp)
	s := 1 / (1 + math.Exp(-xf))
	return float32(th + xf*s*(1-th*th))
}

func cpuMish(a *Tensor) *Tensor {
	a = a.Contiguous()
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			mishFwdAVX(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			os[i] = mish32(as[i])
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs, as := grad[start:end], g[start:end], ad[start:end]
			i := 0
			if useCPUAVX2 && len(as) >= 8 {
				mishBwdAVX(&ds[0], &as[0], &gs[0], len(as))
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				ds[i] += gs[i] * mishGrad32(as[i])
			}
		})
	})
}

func cpuHardswish(a *Tensor) *Tensor {
	a = a.Contiguous()
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			hardSwishFwdAVX(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			x := as[i]
			os[i] = x * min(max(x+3, 0), 6) / 6
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs, as := grad[start:end], g[start:end], ad[start:end]
			i := 0
			if useCPUAVX2 && len(as) >= 8 {
				hardSwishBwdAVX(&ds[0], &as[0], &gs[0], len(as))
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				x := as[i]
				v := x + 3
				m := min(max(v, 0), 6)
				u := gs[i] * (float32(1) / 6)
				ds[i] += u * m
				if v >= 0 && v <= 6 {
					ds[i] += u * x
				}
			}
		})
	})
}

func cpuHardsigmoid(a *Tensor) *Tensor {
	a = a.Contiguous()
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			hardSigmoidFwdAVX(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			os[i] = min(max(as[i]+3, 0), 6) / 6
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs, as := grad[start:end], g[start:end], ad[start:end]
			i := 0
			if useCPUAVX2 && len(as) >= 8 {
				hardSigmoidBwdAVX(&ds[0], &as[0], &gs[0], len(as))
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				v := as[i] + 3
				if v >= 0 && v <= 6 {
					ds[i] += gs[i] * (float32(1) / 6)
				}
			}
		})
	})
}

func Repeat(a *Tensor, repeats ...int) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("repeat", a.Device)
	}
	if len(repeats) != len(a.Shape) {
		panic("autograd: repeat requires one repeat count per axis")
	}
	for _, r := range repeats {
		if r < 1 {
			panic("autograd: repeat counts must be positive")
		}
	}
	t := a
	for axis, r := range repeats {
		if r == 1 {
			continue
		}
		parts := make([]*Tensor, r)
		for i := range parts {
			parts[i] = t
		}
		t = Concat(axis, parts...)
	}
	return t
}

func Flip(a *Tensor, axes ...int) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("flip", a.Device)
	}
	rank := len(a.Shape)
	seen := make([]bool, rank)
	norm := make([]int, 0, len(axes))
	for _, ax := range axes {
		if ax < 0 {
			ax += rank
		}
		if ax < 0 || ax >= rank {
			panic("autograd: flip axis out of range")
		}
		if seen[ax] {
			panic("autograd: duplicate flip axis")
		}
		seen[ax] = true
		norm = append(norm, ax)
	}
	t := a
	if inferenceDevice(a.Device) {
		for _, axis := range norm {
			dim := t.Shape[axis]
			if dim == 0 {
				continue
			}
			parts := make([]*Tensor, dim)
			for i := range parts {
				parts[i] = Slice(t, axis, dim-1-i, dim-i)
			}
			t = Concat(axis, parts...)
		}
		return t
	}
	for _, axis := range norm {
		dim := t.Shape[axis]
		indices := make([]int, dim)
		for i := range indices {
			indices[i] = dim - 1 - i
		}
		t = IndexSelect(t, axis, indices)
	}
	return t
}
