package autograd

func Mish(a *Tensor) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("mish", a.Device)
	}
	return Mul(a, Tanh(Softplus(a)))
}

func Hardswish(a *Tensor) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("hardswish", a.Device)
	}
	return DivScalar(Mul(a, Clamp(AddScalar(a, 3), 0, 6)), 6)
}

func Hardsigmoid(a *Tensor) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("hardsigmoid", a.Device)
	}
	return DivScalar(Clamp(AddScalar(a, 3), 0, 6), 6)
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
