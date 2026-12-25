package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/tensor"
)

// Ones returns a tensor filled with 1.0 on the specified device.
func Ones(shape []int, device tensor.Device, grad bool) (*Tensor, error) {
	return Full(shape, 1, device, grad)
}

func fillFloat32(dst []float32, value float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	if value == 0 && !math.Signbit(float64(value)) {
		clear(dst)
		return
	}
	i := 0
	for ; i+8 <= n; i += 8 {
		dst[i] = value
		dst[i+1] = value
		dst[i+2] = value
		dst[i+3] = value
		dst[i+4] = value
		dst[i+5] = value
		dst[i+6] = value
		dst[i+7] = value
	}
	for ; i < n; i++ {
		dst[i] = value
	}
}

// Full returns a tensor filled with value on the specified device.
func Full(shape []int, value float32, device tensor.Device, grad bool) (*Tensor, error) {
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	n := numel(shape)
	if device == tensor.CPU {
		var data []float32
		if n > 0 {
			data = cpuAllocUninit(n)
			fillFloat32(data, value)
		}
		return &Tensor{
			Data:         data,
			storage:      cpuStorage(data, true),
			Shape:        append([]int(nil), shape...),
			Strides:      strides(shape),
			DType:        Float32,
			Device:       tensor.CPU,
			RequiresGrad: grad,
		}, nil
	}
	data := make([]float32, n)
	fillFloat32(data, value)
	return New(data, shape, device, grad)
}

// ZerosLike returns a zero-filled tensor with the same shape and device as a.
func ZerosLike(a *Tensor, grad bool) (*Tensor, error) {
	if err := a.checkOpen(); err != nil {
		return nil, err
	}
	t, err := Zeros(a.Shape, a.Device, grad)
	if err != nil {
		return nil, err
	}
	t.execution = a.execution
	return t, nil
}

// OnesLike returns a one-filled tensor with the same shape and device as a.
func OnesLike(a *Tensor, grad bool) (*Tensor, error) {
	if err := a.checkOpen(); err != nil {
		return nil, err
	}
	t, err := Ones(a.Shape, a.Device, grad)
	if err != nil {
		return nil, err
	}
	t.execution = a.execution
	return t, nil
}

// Arange returns a 1D tensor with evenly spaced values in [start, end) with step.
func Arange(start, end, step float32, device tensor.Device) (*Tensor, error) {
	if step == 0 || math.IsNaN(float64(step)) || math.IsInf(float64(step), 0) {
		return nil, fmt.Errorf("autograd: invalid Arange step %v", step)
	}
	var vals []float32
	if step > 0 {
		for v := float64(start); v < float64(end); v += float64(step) {
			vals = append(vals, float32(v))
		}
	} else {
		for v := float64(start); v > float64(end); v += float64(step) {
			vals = append(vals, float32(v))
		}
	}
	return New(vals, []int{len(vals)}, device, false)
}

// Linspace returns a 1D tensor of steps evenly spaced values from start to end inclusive.
func Linspace(start, end float32, steps int, device tensor.Device) (*Tensor, error) {
	if steps < 0 {
		return nil, fmt.Errorf("autograd: Linspace steps must be non-negative")
	}
	vals := make([]float32, steps)
	if steps == 1 {
		vals[0] = start
	} else if steps > 1 {
		s, e := float64(start), float64(end)
		for i := 0; i < steps; i++ {
			vals[i] = float32(s + (e-s)*float64(i)/float64(steps-1))
		}
	}
	return New(vals, []int{steps}, device, false)
}

// Eye returns an n x n identity matrix on the specified device.
func Eye(n int, device tensor.Device) (*Tensor, error) {
	if n < 0 {
		return nil, fmt.Errorf("autograd: Eye size must be non-negative")
	}
	data := make([]float32, n*n)
	for i := 0; i < n; i++ {
		data[i*n+i] = 1
	}
	return New(data, []int{n, n}, device, false)
}

// Randn returns a tensor populated with standard normal N(0,1) samples using seed.
func Randn(shape []int, device tensor.Device, grad bool, seed int64) (*Tensor, error) {
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	n := numel(shape)
	data := make([]float32, n)
	rng := rand.New(rand.NewSource(seed))
	for i := range data {
		data[i] = float32(rng.NormFloat64())
	}
	return New(data, shape, device, grad)
}

// CausalMask creates an additive upper-triangular causal attention mask of shape
// [1, 1, seqLen, seqLen] with 0 on/below the diagonal and -1e9 above it.
func CausalMask(seqLen int, device tensor.Device) (*Tensor, error) {
	if seqLen < 1 {
		return nil, fmt.Errorf("autograd: CausalMask seqLen must be positive")
	}
	data := make([]float32, seqLen*seqLen)
	for i := 0; i < seqLen; i++ {
		for j := i + 1; j < seqLen; j++ {
			data[i*seqLen+j] = -1e9
		}
	}
	return New(data, []int{1, 1, seqLen, seqLen}, device, false)
}

// Neg returns the elementwise negation -a.
func Neg(a *Tensor) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("neg", a.Device)
	}
	return MulScalar(a, -1)
}

// SiLU applies the Sigmoid Linear Unit (Swish) activation: x * sigmoid(x).
func SiLU(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnarySiLU, "silu", a)
	}
	if dispatchBackend("silu", a.Device) {
		return gpuUnary(a.Contiguous(), 15)
	}
	a = a.Contiguous()
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			siluFwdAVX(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			x := as[i]
			os[i] = x * sigmoid32(x)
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
			if useCPUAVX2 && len(gs) >= 8 {
				siluBwdAVX(&ds[0], &as[0], &gs[0], len(gs))
				i = len(gs) &^ 7
			}
			for ; i < len(gs); i++ {
				x := as[i]
				s := sigmoid32(x)
				ds[i] += gs[i] * s * (1 + x*(1-s))
			}
		})
	})
}

// LeakyReLU applies max(x, negativeSlope*x) elementwise.
func LeakyReLU(a *Tensor, negativeSlope float32) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceLeakyReLU(a, negativeSlope)
	}
	if dispatchBackend("leaky_relu", a.Device) {
		a = a.Contiguous()
		out := mustAlloc(a.Numel())
		ap, yp, n := ptr(a.buf), ptr(out), int32(a.Numel())
		launch("leaky_relu_f", int(n), unsafe.Pointer(&ap), unsafe.Pointer(&yp), unsafe.Pointer(&n), unsafe.Pointer(&negativeSlope))
		return resultGPU(out, a.Shape, []*Tensor{a}, func(g *cuda.Buffer) {
			if dx := a.ensureGradGPU(); dx != nil {
				gp, dp := ptr(g), ptr(dx)
				launch("leaky_relu_b", int(n), unsafe.Pointer(&ap), unsafe.Pointer(&gp), unsafe.Pointer(&dp), unsafe.Pointer(&n), unsafe.Pointer(&negativeSlope))
			}
		})
	}
	a = a.Contiguous()
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			leakyReluFwdAVX(&os[0], &as[0], len(as), negativeSlope)
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			x := as[i]
			if x > 0 {
				os[i] = x
			} else {
				os[i] = x * negativeSlope
			}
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
				leakyReluBwdAVX(&ds[0], &as[0], &gs[0], len(as), negativeSlope)
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				if as[i] > 0 {
					ds[i] += gs[i]
				} else {
					ds[i] += gs[i] * negativeSlope
				}
			}
		})
	})
}

// ELU applies x if x > 0 else alpha*(exp(x)-1) elementwise.
func ELU(a *Tensor, alpha float32) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceELU(a, alpha)
	}
	if dispatchBackend("elu", a.Device) {
		a = a.Contiguous()
		out := mustAlloc(a.Numel())
		ap, yp, n := ptr(a.buf), ptr(out), int32(a.Numel())
		launch("elu_f", int(n), unsafe.Pointer(&ap), unsafe.Pointer(&yp), unsafe.Pointer(&n), unsafe.Pointer(&alpha))
		return resultGPU(out, a.Shape, []*Tensor{a}, func(g *cuda.Buffer) {
			if dx := a.ensureGradGPU(); dx != nil {
				gp, dp := ptr(g), ptr(dx)
				launch("elu_b", int(n), unsafe.Pointer(&ap), unsafe.Pointer(&yp), unsafe.Pointer(&gp), unsafe.Pointer(&dp), unsafe.Pointer(&n), unsafe.Pointer(&alpha))
			}
		})
	}
	a = a.Contiguous()
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			eluFwdAVX(&os[0], &as[0], len(as), alpha)
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			x := as[i]
			if x > 0 {
				os[i] = x
			} else {
				os[i] = alpha * float32(math.Expm1(float64(x)))
			}
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs, as, ys := grad[start:end], g[start:end], ad[start:end], out[start:end]
			i := 0
			if useCPUAVX2 && len(as) >= 8 {
				eluBwdAVX(&ds[0], &as[0], &ys[0], &gs[0], len(as), alpha)
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				if as[i] > 0 {
					ds[i] += gs[i]
				} else {
					ds[i] += gs[i] * (ys[i] + alpha)
				}
			}
		})
	})
}

// Var computes the variance along the specified axes (with Bessel's correction when unbiased is true).
func Var(a *Tensor, unbiased bool, axes ...int) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("var", a.Device)
	}
	if len(axes) == 0 {
		axes = lossAxes(a.Shape)
	}
	m := Mean(a, axes...)
	// Reshape m with size-1 reduced axes so it broadcasts cleanly against a.
	selected := make([]bool, len(a.Shape))
	count := 1
	for _, ax := range axes {
		if ax < 0 {
			ax += len(a.Shape)
		}
		if ax < 0 || ax >= len(a.Shape) || selected[ax] {
			panic("autograd: invalid axis")
		}
		selected[ax] = true
		count *= a.Shape[ax]
	}
	bShape := make([]int, len(a.Shape))
	for i, d := range a.Shape {
		if selected[i] {
			bShape[i] = 1
		} else {
			bShape[i] = d
		}
	}
	diff := Sub(a, Reshape(m, bShape...))
	sq := Mul(diff, diff)
	sumSq := Sum(sq, axes...)
	denom := count
	if unbiased {
		denom = count - 1
	}
	if denom <= 0 {
		return MulScalar(sumSq, float32(math.NaN()))
	}
	return DivScalar(sumSq, float32(denom))
}

// Std computes the standard deviation along the specified axes: sqrt(Var + eps).
func Std(a *Tensor, unbiased bool, eps float32, axes ...int) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("std", a.Device)
	}
	v := Var(a, unbiased, axes...)
	if eps > 0 {
		v = AddScalar(v, eps)
	}
	return Sqrt(v)
}

// Where selects elements from x where cond[i] is true and from y otherwise.
// cond must have length equal to the broadcast shape's element count.
func Where(cond []bool, x, y *Tensor) *Tensor {
	same(x, y)
	if inferenceDevice(x.Device) || dispatchBackend("where", x.Device) {
		// Compose on GPU via float32 mask tensor.
		shape := bshape(x.Shape, y.Shape)
		if len(cond) != numel(shape) {
			panic("autograd: Where condition length mismatch")
		}
		mData := make([]float32, len(cond))
		invData := make([]float32, len(cond))
		for i, c := range cond {
			if c {
				mData[i] = 1
			} else {
				invData[i] = 1
			}
		}
		m, err := New(mData, shape, x.Device, false)
		if err != nil {
			panic(err)
		}
		inv, err := New(invData, shape, x.Device, false)
		if err != nil {
			m.Close()
			panic(err)
		}
		m.ephemeral, inv.ephemeral = true, true
		m.execution, inv.execution = x.execution, x.execution
		return Add(Mul(x, m), Mul(y, inv))
	}
	x, y = x.Contiguous(), y.Contiguous()
	shape := bshape(x.Shape, y.Shape)
	n := numel(shape)
	if len(cond) != n {
		panic("autograd: Where condition length mismatch")
	}
	condCopy := append([]bool(nil), cond...)
	xi, yi := makeBroadcastIndex(shape, x.Shape), makeBroadcastIndex(shape, y.Shape)
	equal := xi.kind == 1 && yi.kind == 1
	out := cpuAllocUninit(n)
	if equal {
		parallelFor(n, func(start, end int) {
			for i := start; i < end; i++ {
				if condCopy[i] {
					out[i] = x.Data[i]
				} else {
					out[i] = y.Data[i]
				}
			}
		})
	} else {
		parallelFor(n, func(start, end int) {
			for i := start; i < end; i++ {
				if condCopy[i] {
					out[i] = x.Data[xi.at(i)]
				} else {
					out[i] = y.Data[yi.at(i)]
				}
			}
		})
	}
	return result(out, shape, []*Tensor{x, y}, func(g []float32) {
		dx := x.ensureGradCPU()
		dy := y.ensureGradCPU()
		if equal {
			parallelFor(n, func(start, end int) {
				for i := start; i < end; i++ {
					if condCopy[i] {
						if dx != nil {
							dx[i] += g[i]
						}
					} else {
						if dy != nil {
							dy[i] += g[i]
						}
					}
				}
			})
			return
		}
		for i := 0; i < n; i++ {
			if condCopy[i] {
				if dx != nil {
					dx[xi.at(i)] += g[i]
				}
			} else {
				if dy != nil {
					dy[yi.at(i)] += g[i]
				}
			}
		}
	})
}

// MaskedFill replaces elements where mask[i] is true with value; masked positions
// receive zero gradient during backward.
func MaskedFill(a *Tensor, mask []bool, value float32) *Tensor {
	if len(mask) != a.Numel() {
		panic("autograd: MaskedFill mask length mismatch")
	}
	if inferenceDevice(a.Device) || dispatchBackend("masked_fill", a.Device) {
		fill, err := Full(a.Shape, value, a.Device, false)
		if err != nil {
			panic(err)
		}
		fill.ephemeral = true
		fill.execution = a.execution
		return Where(mask, fill, a)
	}
	a = a.Contiguous()
	maskCopy := append([]bool(nil), mask...)
	n := len(a.Data)
	out := cpuAllocUninit(n)
	parallelFor(n, func(start, end int) {
		for i := start; i < end; i++ {
			if maskCopy[i] {
				out[i] = value
			} else {
				out[i] = a.Data[i]
			}
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		dx := a.ensureGradCPU()
		if dx == nil {
			return
		}
		parallelFor(n, func(start, end int) {
			for i := start; i < end; i++ {
				if !maskCopy[i] {
					dx[i] += g[i]
				}
			}
		})
	})
}

// ArgMax returns the indices of maximum values along axis, along with the reduced shape.
func ArgMax(a *Tensor, axis int) ([]int, []int) {
	return argReduce(a, axis, true)
}

// ArgMin returns the indices of minimum values along axis, along with the reduced shape.
func ArgMin(a *Tensor, axis int) ([]int, []int) {
	return argReduce(a, axis, false)
}

// tensorReadData returns a contiguous view of a's values without copying
// contiguous CPU tensors. A non-nil temp must be closed by the caller.
func tensorReadData(a *Tensor) ([]float32, *Tensor, error) {
	if a.Device == tensor.CPU {
		if a.IsContiguous() {
			return a.Data, nil, nil
		}
		c := a.Contiguous()
		return c.Data, c, nil
	}
	data, err := a.ToHost()
	return data, nil, err
}

func argReduce(a *Tensor, axis int, findMax bool) ([]int, []int) {
	a.assertOpen()
	if axis < 0 {
		axis += len(a.Shape)
	}
	if axis < 0 || axis >= len(a.Shape) {
		panic("autograd: invalid axis")
	}
	dim := a.Shape[axis]
	if dim == 0 {
		panic("autograd: arg reduction on empty axis")
	}
	data, temp, err := tensorReadData(a)
	if err != nil {
		panic(err)
	}
	if temp != nil {
		defer temp.Close()
	}
	outer := numel(a.Shape[:axis])
	inner := numel(a.Shape[axis+1:])
	outShape := make([]int, 0, len(a.Shape)-1)
	outShape = append(outShape, a.Shape[:axis]...)
	outShape = append(outShape, a.Shape[axis+1:]...)
	indices := make([]int, outer*inner)
	for o := 0; o < outer; o++ {
		for in := 0; in < inner; in++ {
			bestIdx := 0
			bestVal := data[(o*dim)*inner+in]
			for k := 1; k < dim; k++ {
				v := data[(o*dim+k)*inner+in]
				if (findMax && v > bestVal) || (!findMax && v < bestVal) {
					bestVal = v
					bestIdx = k
				}
			}
			indices[o*inner+in] = bestIdx
		}
	}
	return indices, outShape
}

// Split divides a tensor into slices of the given sizes along axis.
func Split(a *Tensor, sizes []int, axis int) []*Tensor {
	if axis < 0 {
		axis += len(a.Shape)
	}
	if axis < 0 || axis >= len(a.Shape) {
		panic("autograd: invalid split axis")
	}
	total := 0
	for _, s := range sizes {
		if s < 0 {
			panic("autograd: negative split size")
		}
		total += s
	}
	if total != a.Shape[axis] {
		panic("autograd: split sizes do not sum to axis length")
	}
	out := make([]*Tensor, len(sizes))
	pos := 0
	for i, s := range sizes {
		out[i] = Slice(a, axis, pos, pos+s)
		pos += s
	}
	return out
}

// Chunk splits a tensor into at most chunks roughly equal pieces along axis.
func Chunk(a *Tensor, chunks, axis int) []*Tensor {
	if chunks < 1 {
		panic("autograd: chunk count must be positive")
	}
	if axis < 0 {
		axis += len(a.Shape)
	}
	if axis < 0 || axis >= len(a.Shape) {
		panic("autograd: invalid chunk axis")
	}
	dim := a.Shape[axis]
	chunkSize := (dim + chunks - 1) / chunks
	if chunkSize == 0 {
		return nil
	}
	var out []*Tensor
	for pos := 0; pos < dim; pos += chunkSize {
		end := min(pos+chunkSize, dim)
		out = append(out, Slice(a, axis, pos, end))
	}
	return out
}

// Activation layers for Sequential composition.
type ReLULayer struct{}

func (ReLULayer) Forward(x *Tensor) *Tensor { return ReLU(x) }

type SiLULayer struct{}

func (SiLULayer) Forward(x *Tensor) *Tensor { return SiLU(x) }

type SigmoidLayer struct{}

func (SigmoidLayer) Forward(x *Tensor) *Tensor { return Sigmoid(x) }

type TanhLayer struct{}

func (TanhLayer) Forward(x *Tensor) *Tensor { return Tanh(x) }

type LeakyReLULayer struct{ NegativeSlope float32 }

func (l LeakyReLULayer) Forward(x *Tensor) *Tensor { return LeakyReLU(x, l.NegativeSlope) }

type ELULayer struct{ Alpha float32 }

func (l ELULayer) Forward(x *Tensor) *Tensor {
	alpha := l.Alpha
	if alpha == 0 {
		alpha = 1
	}
	return ELU(x, alpha)
}
