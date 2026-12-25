package autograd

import (
	"math"
	"sort"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
)

// Norm computes the p-norm along axis.
func Norm(a *Tensor, p float32, axis int, keepdim bool) *Tensor {
	dispatchBackend("norm", a.Device)
	rank := len(a.Shape)
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		panic("autograd: invalid norm axis")
	}
	if p <= 0 || math.IsNaN(float64(p)) || math.IsInf(float64(p), 0) {
		panic("autograd: norm p must be finite and positive")
	}
	var out *Tensor
	switch p {
	case 1:
		out = Sum(Abs(a), axis)
	case 2:
		out = Sqrt(AddScalar(Sum(Mul(a, a), axis), 1e-12))
	default:
		out = PowScalar(Sum(PowScalar(Abs(a), p), axis), 1/p)
	}
	if keepdim {
		out = Unsqueeze(out, axis)
	}
	return out
}

func padAxis(a *Tensor, axis, before, after int, value float32) *Tensor {
	if before == 0 && after == 0 {
		return a
	}
	parts := make([]*Tensor, 0, 3)
	created := make([]*Tensor, 0, 2)
	ok := false
	defer func() {
		if !ok {
			for _, p := range created {
				p.Close()
			}
		}
	}()
	addPad := func(n int) {
		if n == 0 {
			return
		}
		shape := append([]int(nil), a.Shape...)
		shape[axis] = n
		pad, err := Full(shape, value, a.Device, false)
		if err != nil {
			panic(err)
		}
		pad.execution = a.execution
		pad.ephemeral = true
		created = append(created, pad)
		parts = append(parts, pad)
	}
	addPad(before)
	parts = append(parts, a)
	addPad(after)
	out := Concat(axis, parts...)
	ok = true
	return out
}

// Pad1d pads the last axis with value.
func Pad1d(a *Tensor, padLeft, padRight int, value float32) *Tensor {
	dispatchBackend("pad1d", a.Device)
	rank := len(a.Shape)
	if rank < 1 {
		panic("autograd: Pad1d requires rank >= 1")
	}
	if padLeft < 0 || padRight < 0 {
		panic("autograd: Pad1d negative padding")
	}
	if padLeft == 0 && padRight == 0 {
		return a
	}
	return padAxis(a, rank-1, padLeft, padRight, value)
}

// Pad2d pads the last two axes with value.
func Pad2d(a *Tensor, padLeft, padRight, padTop, padBottom int, value float32) *Tensor {
	dispatchBackend("pad2d", a.Device)
	rank := len(a.Shape)
	if rank < 2 {
		panic("autograd: Pad2d requires rank >= 2")
	}
	if padLeft < 0 || padRight < 0 || padTop < 0 || padBottom < 0 {
		panic("autograd: Pad2d negative padding")
	}
	if padLeft == 0 && padRight == 0 && padTop == 0 && padBottom == 0 {
		return a
	}
	t := padAxis(a, rank-1, padLeft, padRight, value)
	return padAxis(t, rank-2, padTop, padBottom, value)
}

type PadMode int

const (
	PadConstant PadMode = iota
	PadReflect
	PadReplicate
)

func reflectPadIndices(dim, before, after int) []int {
	indices := make([]int, dim+before+after)
	period := 2 * (dim - 1)
	for i := range indices {
		t := i - before
		if t < 0 {
			t = -t
		} else if t >= dim {
			t = period - t
		}
		indices[i] = t
	}
	return indices
}

func replicatePadIndices(dim, before, after int) []int {
	indices := make([]int, dim+before+after)
	for i := range indices {
		t := i - before
		if t < 0 {
			t = 0
		} else if t >= dim {
			t = dim - 1
		}
		indices[i] = t
	}
	return indices
}

func padAxisReflect(a *Tensor, axis, before, after int) *Tensor {
	dim := a.Shape[axis]
	if before >= dim || after >= dim {
		panic("autograd: reflection padding must be smaller than input dimension")
	}
	if before == 0 && after == 0 {
		return a
	}
	return IndexSelect(a, axis, reflectPadIndices(dim, before, after))
}

func padAxisReplicate(a *Tensor, axis, before, after int) *Tensor {
	dim := a.Shape[axis]
	if dim < 1 {
		panic("autograd: replication padding requires non-empty dimension")
	}
	if before == 0 && after == 0 {
		return a
	}
	return IndexSelect(a, axis, replicatePadIndices(dim, before, after))
}

// Pad1dWithMode pads the last axis using constant, reflect, or replicate mode.
func Pad1dWithMode(a *Tensor, padLeft, padRight int, mode PadMode, value float32) *Tensor {
	dispatchBackend("pad1d_with_mode", a.Device)
	rank := len(a.Shape)
	if rank < 1 {
		panic("autograd: Pad1dWithMode requires rank >= 1")
	}
	if padLeft < 0 || padRight < 0 {
		panic("autograd: Pad1dWithMode negative padding")
	}
	switch mode {
	case PadConstant:
		return Pad1d(a, padLeft, padRight, value)
	case PadReflect:
		return padAxisReflect(a, rank-1, padLeft, padRight)
	case PadReplicate:
		return padAxisReplicate(a, rank-1, padLeft, padRight)
	default:
		panic("autograd: invalid pad mode")
	}
}

// Pad2dWithMode pads the last two axes using constant, reflect, or replicate mode.
func Pad2dWithMode(a *Tensor, padLeft, padRight, padTop, padBottom int, mode PadMode, value float32) *Tensor {
	dispatchBackend("pad2d_with_mode", a.Device)
	rank := len(a.Shape)
	if rank < 2 {
		panic("autograd: Pad2dWithMode requires rank >= 2")
	}
	if padLeft < 0 || padRight < 0 || padTop < 0 || padBottom < 0 {
		panic("autograd: Pad2dWithMode negative padding")
	}
	switch mode {
	case PadConstant:
		return Pad2d(a, padLeft, padRight, padTop, padBottom, value)
	case PadReflect:
		h, w := a.Shape[rank-2], a.Shape[rank-1]
		if padLeft >= w || padRight >= w || padTop >= h || padBottom >= h {
			panic("autograd: reflection padding must be smaller than input dimension")
		}
		if padLeft == 0 && padRight == 0 && padTop == 0 && padBottom == 0 {
			return a
		}
		t := padAxisReflect(a, rank-1, padLeft, padRight)
		return padAxisReflect(t, rank-2, padTop, padBottom)
	case PadReplicate:
		h, w := a.Shape[rank-2], a.Shape[rank-1]
		if h < 1 || w < 1 {
			panic("autograd: replication padding requires non-empty dimension")
		}
		if padLeft == 0 && padRight == 0 && padTop == 0 && padBottom == 0 {
			return a
		}
		t := padAxisReplicate(a, rank-1, padLeft, padRight)
		return padAxisReplicate(t, rank-2, padTop, padBottom)
	default:
		panic("autograd: invalid pad mode")
	}
}

// CumSum computes the cumulative sum along axis.
func CumSum(a *Tensor, axis int) *Tensor {
	useCUDA := dispatchBackend("cumsum", a.Device)
	rank := len(a.Shape)
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		panic("autograd: invalid cumsum axis")
	}
	a = a.Contiguous()
	outer, dim, inner := axisParts(a.Shape, axis)
	shape := append([]int(nil), a.Shape...)
	if useCUDA {
		out := mustAlloc(a.Numel())
		out32, dim32, inner32 := int32(outer), int32(dim), int32(inner)
		xp, yp := ptr(a.buf), ptr(out)
		extraLaunch("cumsum_f", outer*inner, unsafe.Pointer(&xp), unsafe.Pointer(&yp),
			unsafe.Pointer(&out32), unsafe.Pointer(&dim32), unsafe.Pointer(&inner32))
		return resultGPU(out, shape, []*Tensor{a}, func(g *cuda.Buffer) {
			dx := a.ensureGradGPU()
			if dx == nil {
				return
			}
			gp, dp := ptr(g), ptr(dx)
			extraLaunch("cumsum_b", outer*inner, unsafe.Pointer(&gp), unsafe.Pointer(&dp),
				unsafe.Pointer(&out32), unsafe.Pointer(&dim32), unsafe.Pointer(&inner32))
		})
	}
	out := cpuAllocUninit(len(a.Data))
	for o := 0; o < outer; o++ {
		base := o * dim * inner
		for k := 0; k < dim; k++ {
			row := base + k*inner
			for in := 0; in < inner; in++ {
				v := a.Data[row+in]
				if k > 0 {
					v += out[row-inner+in]
				}
				out[row+in] = v
			}
		}
	}
	return result(out, shape, []*Tensor{a}, func(g []float32) {
		dx := a.ensureGradCPU()
		if dx == nil {
			return
		}
		rev := make([]float32, inner)
		for o := 0; o < outer; o++ {
			clear(rev)
			for k := dim - 1; k >= 0; k-- {
				row := (o*dim + k) * inner
				for in := 0; in < inner; in++ {
					rev[in] += g[row+in]
					dx[row+in] += rev[in]
				}
			}
		}
	})
}

// TopK returns the largest or smallest k values and their indices along axis.
func TopK(a *Tensor, k int, axis int, largest bool) (*Tensor, []int) {
	a.assertOpen()
	rank := len(a.Shape)
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		panic("autograd: invalid topk axis")
	}
	dim := a.Shape[axis]
	if k < 1 || k > dim {
		panic("autograd: topk k out of range")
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
	outShape := append([]int(nil), a.Shape...)
	outShape[axis] = k
	indices := make([]int, outer*k*inner)
	order := make([]int, dim)
	for o := 0; o < outer; o++ {
		for in := 0; in < inner; in++ {
			for i := range order {
				order[i] = i
			}
			sort.SliceStable(order, func(i, j int) bool {
				vi := data[(o*dim+order[i])*inner+in]
				vj := data[(o*dim+order[j])*inner+in]
				if largest {
					return vi > vj
				}
				return vi < vj
			})
			for p := 0; p < k; p++ {
				indices[(o*k+p)*inner+in] = order[p]
			}
		}
	}
	return Gather(a, axis, indices, outShape), indices
}
