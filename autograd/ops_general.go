package autograd

import (
	"math"
	"sort"

	"github.com/yh2237/gograd/tensor"
)

func normalizeGeneralAxis(rank, axis int, op string) int {
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		panic("autograd: invalid " + op + " axis")
	}
	return axis
}

func normalizeGeneralAxes(rank int, axes []int) ([]int, []bool) {
	selected := make([]bool, rank)
	norm := make([]int, 0, len(axes))
	for _, ax := range axes {
		if ax < 0 {
			ax += rank
		}
		if ax < 0 || ax >= rank || selected[ax] {
			panic("autograd: invalid axis")
		}
		selected[ax] = true
		norm = append(norm, ax)
	}
	return norm, selected
}

func reduceAxesOrDefault(rank int, axes []int) ([]int, []bool) {
	if len(axes) == 0 {
		axes = make([]int, rank)
		for i := range axes {
			axes[i] = i
		}
	}
	return normalizeGeneralAxes(rank, axes)
}

// Linear applies x @ w^T + b with optional bias b of shape [out].
func Linear(x, w, b *Tensor) *Tensor {
	if !inferenceDevice(x.Device) {
		dispatchBackend("linear", x.Device)
	}
	same(x, w, b)
	if len(x.Shape) < 1 || len(w.Shape) != 2 {
		panic("autograd: invalid Linear rank")
	}
	in := x.Shape[len(x.Shape)-1]
	if w.Shape[1] != in {
		panic("autograd: invalid Linear dimensions")
	}
	out := w.Shape[0]
	if b != nil && (len(b.Shape) != 1 || b.Shape[0] != out) {
		panic("autograd: invalid Linear bias shape")
	}
	squeezed := false
	if len(x.Shape) == 1 {
		x = Reshape(x, 1, in)
		squeezed = true
	}
	var y *Tensor
	if inferenceDevice(x.Device) {
		wt := Transpose(w, 0, 1)
		func() {
			defer func() {
				if r := recover(); r != nil {
					wt.Close()
					panic(r)
				}
			}()
			y = MatMul(x, wt)
		}()
		wt.releaseRequested.Store(true)
		if b != nil {
			y = Add(y, b)
		}
	} else if b != nil {
		y = matMulTransBBias(x, w, b)
	} else {
		y = matMulTransB(x, w)
	}
	if squeezed {
		y = Reshape(y, out)
	}
	return y
}

// RMSNorm normalizes the last axis by its root mean square. A nil weight skips
// the affine scale and works on every device through composition.
func RMSNorm(x, weight *Tensor, eps float32) *Tensor {
	if weight != nil {
		return RMSNormLast(x, weight, eps)
	}
	if !inferenceDevice(x.Device) {
		dispatchBackend("rms_norm", x.Device)
	}
	x.assertOpen()
	if len(x.Shape) < 1 || x.Shape[len(x.Shape)-1] < 1 || eps <= 0 || math.IsNaN(float64(eps)) || math.IsInf(float64(eps), 0) {
		panic("autograd: invalid RMSNorm shape or epsilon")
	}
	sq := Mul(x, x)
	mean := Mean(sq, len(x.Shape)-1)
	shifted := AddScalar(mean, eps)
	inv := PowScalar(shifted, -0.5)
	shape := append(append([]int(nil), mean.Shape...), 1)
	return Mul(x, Reshape(inv, shape...))
}

type Conv1dOptions struct {
	Stride, Padding, Dilation, Groups int
	ChannelsLast                      bool
}

func normalizeConv1dOptions(opts Conv1dOptions) Conv1dOptions {
	if opts.Stride == 0 {
		opts.Stride = 1
	}
	if opts.Dilation == 0 {
		opts.Dilation = 1
	}
	if opts.Groups == 0 {
		opts.Groups = 1
	}
	return opts
}

// Conv1dWithOptions applies a 1D convolution with [N,C,L] input when
// ChannelsLast is false and [N,L,C] input when true.
func Conv1dWithOptions(x, w, b *Tensor, opts Conv1dOptions) *Tensor {
	if !inferenceDevice(x.Device) {
		dispatchBackend("conv1d_with_options", x.Device)
	}
	opts = normalizeConv1dOptions(opts)
	if opts.Stride < 1 || opts.Dilation < 1 || opts.Padding < 0 || opts.Groups < 1 {
		panic("autograd: invalid Conv1d options")
	}
	same(x, w, b)
	if len(x.Shape) != 3 || len(w.Shape) != 3 || w.Shape[2] < 1 {
		panic("autograd: conv1d shape")
	}
	var n, inC, length int
	if opts.ChannelsLast {
		n, length, inC = x.Shape[0], x.Shape[1], x.Shape[2]
	} else {
		n, inC, length = x.Shape[0], x.Shape[1], x.Shape[2]
	}
	outC := w.Shape[0]
	if n < 1 || inC < 1 || length < 1 || outC < 1 || inC%opts.Groups != 0 || outC%opts.Groups != 0 || w.Shape[1] != inC/opts.Groups {
		panic("autograd: conv1d shape")
	}
	if b != nil && (len(b.Shape) != 1 || b.Shape[0] != outC) {
		panic("autograd: conv1d bias shape")
	}
	if opts.Groups == 1 {
		if !opts.ChannelsLast {
			xT := Transpose(x, 1, 2)
			y := Conv1dGEMMStride(xT, w, b, opts.Stride, opts.Padding, opts.Dilation)
			return Transpose(y, 1, 2)
		}
		return Conv1dGEMMStride(x, w, b, opts.Stride, opts.Padding, opts.Dilation)
	}
	if !opts.ChannelsLast {
		x = Transpose(x, 1, 2)
	}
	cg, og := inC/opts.Groups, outC/opts.Groups
	ys := make([]*Tensor, opts.Groups)
	for g := 0; g < opts.Groups; g++ {
		xg := Slice(x, 2, g*cg, (g+1)*cg)
		wg := Slice(w, 0, g*og, (g+1)*og)
		var bg *Tensor
		if b != nil {
			bg = Slice(b, 0, g*og, (g+1)*og)
		}
		ys[g] = Conv1dGEMMStride(xg, wg, bg, opts.Stride, opts.Padding, opts.Dilation)
	}
	y := Concat(2, ys...)
	if !opts.ChannelsLast {
		y = Transpose(y, 1, 2)
	}
	return y
}

type GroupNormOptions struct {
	Eps          float32
	ChannelsLast bool
}

// GroupNormWithOptions normalizes groups over arbitrary spatial rank. A nil
// weight or bias skips that half of the optional affine transform.
func GroupNormWithOptions(x, w, b *Tensor, groups int, opts GroupNormOptions) *Tensor {
	if !inferenceDevice(x.Device) {
		dispatchBackend("group_norm_with_options", x.Device)
	}
	same(x, w, b)
	eps := opts.Eps
	if eps == 0 {
		eps = 1e-5
	}
	if eps < 0 || math.IsNaN(float64(eps)) || math.IsInf(float64(eps), 0) {
		panic("autograd: invalid GroupNorm epsilon")
	}
	rank := len(x.Shape)
	if rank < 2 || groups < 1 {
		panic("autograd: invalid GroupNorm rank or group count")
	}
	n := x.Shape[0]
	var c, spatial int
	if opts.ChannelsLast {
		c = x.Shape[rank-1]
		spatial = 1
		for _, d := range x.Shape[1 : rank-1] {
			if d < 1 {
				panic("autograd: invalid GroupNorm shape")
			}
			spatial *= d
		}
	} else {
		c = x.Shape[1]
		spatial = 1
		for _, d := range x.Shape[2:] {
			if d < 1 {
				panic("autograd: invalid GroupNorm shape")
			}
			spatial *= d
		}
	}
	if n < 1 || c < 1 || spatial < 1 || c%groups != 0 {
		panic("autograd: invalid GroupNorm shape")
	}
	if w != nil && (len(w.Shape) != 1 || w.Shape[0] != c) {
		panic("autograd: GroupNorm weight shape")
	}
	if b != nil && (len(b.Shape) != 1 || b.Shape[0] != c) {
		panic("autograd: GroupNorm bias shape")
	}
	if rank == 3 && opts.ChannelsLast && w != nil && b != nil {
		return GroupNorm(x, w, b, groups, eps)
	}
	cg := c / groups
	var xr *Tensor
	nchwShape := make([]int, rank)
	if opts.ChannelsLast {
		perm := make([]int, rank)
		perm[0] = 0
		perm[1] = rank - 1
		nchwShape[0], nchwShape[1] = n, c
		for i := 0; i < rank-2; i++ {
			perm[2+i] = 1 + i
			nchwShape[2+i] = x.Shape[1+i]
		}
		xr = Reshape(Permute(x, perm...), n, groups, cg*spatial)
	} else {
		copy(nchwShape, x.Shape)
		xr = Reshape(x, n, groups, cg*spatial)
	}
	mean := Reshape(Mean(xr, 2), n, groups, 1)
	centered := Sub(xr, mean)
	variance := Reshape(Mean(Mul(centered, centered), 2), n, groups, 1)
	inv := PowScalar(AddScalar(variance, eps), -0.5)
	y := Reshape(Mul(centered, inv), nchwShape...)
	if opts.ChannelsLast {
		invPerm := make([]int, rank)
		invPerm[0] = 0
		for j := 1; j < rank-1; j++ {
			invPerm[j] = j + 1
		}
		invPerm[rank-1] = 1
		y = Permute(y, invPerm...)
	}
	if w != nil || b != nil {
		affineShape := make([]int, rank)
		for i := range affineShape {
			affineShape[i] = 1
		}
		if opts.ChannelsLast {
			affineShape[rank-1] = c
		} else {
			affineShape[1] = c
		}
		if w != nil {
			y = Mul(y, Reshape(w, affineShape...))
		}
		if b != nil {
			y = Add(y, Reshape(b, affineShape...))
		}
	}
	return y
}

func SumKeepDim(a *Tensor, axes ...int) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("sum_keep_dim", a.Device)
	}
	a.assertOpen()
	rank := len(a.Shape)
	norm, selected := reduceAxesOrDefault(rank, axes)
	out := Sum(a, norm...)
	shape := make([]int, rank)
	for i := range shape {
		if selected[i] {
			shape[i] = 1
		} else {
			shape[i] = a.Shape[i]
		}
	}
	if rank == 0 {
		return out
	}
	return Reshape(out, shape...)
}

func MeanKeepDim(a *Tensor, axes ...int) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("mean_keep_dim", a.Device)
	}
	a.assertOpen()
	rank := len(a.Shape)
	norm, selected := reduceAxesOrDefault(rank, axes)
	out := Mean(a, norm...)
	shape := make([]int, rank)
	for i := range shape {
		if selected[i] {
			shape[i] = 1
		} else {
			shape[i] = a.Shape[i]
		}
	}
	if rank == 0 {
		return out
	}
	return Reshape(out, shape...)
}

// LogSumExp computes a stable log-sum-exp reduction along axis.
func LogSumExp(a *Tensor, axis int, keepDim bool) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("log_sum_exp", a.Device)
	}
	a.assertOpen()
	axis = normalizeGeneralAxis(len(a.Shape), axis, "log_sum_exp")
	maxVals, _ := MaxAxis(a, axis, true)
	// Clamping maps an all -Inf maximum to the smallest finite float, so
	// subtract and add produce -Inf without evaluating -Inf - -Inf.
	safeMax := Clamp(maxVals, -math.MaxFloat32, math.MaxFloat32)
	shifted := Sub(a, safeMax)
	sum := SumKeepDim(Exp(shifted), axis)
	out := Add(Log(sum), safeMax)
	if !keepDim {
		out = SqueezeAxis(out, axis)
	}
	return out
}

// Prod reduces products along axes. One zero in a slice gives that zero the
// product of the non-zero elements; two or more zeros zero every gradient.
func Prod(a *Tensor, axes ...int) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("prod", a.Device)
	}
	a.assertOpen()
	if a.Device == tensor.CPU {
		return prodCPU(a, axes...)
	}
	return prodComposed(a, axes...)
}

func prodCPU(a *Tensor, axes ...int) *Tensor {
	a = a.Contiguous()
	_, selected := reduceAxesOrDefault(len(a.Shape), axes)
	outShape := make([]int, 0, len(a.Shape))
	for i, d := range a.Shape {
		if !selected[i] {
			outShape = append(outShape, d)
		}
	}
	outN := numel(outShape)
	prod := make([]float32, outN)
	for i := range prod {
		prod[i] = 1
	}
	zeros := make([]int, outN)
	mapAt := func(i int) int {
		j := 0
		stride := 1
		for d := len(a.Shape) - 1; d >= 0; d-- {
			if selected[d] {
				continue
			}
			j += ((i / a.Strides[d]) % a.Shape[d]) * stride
			stride *= a.Shape[d]
		}
		return j
	}
	for i, x := range a.Data {
		j := mapAt(i)
		if x == 0 {
			zeros[j]++
		} else {
			prod[j] *= x
		}
	}
	v := cpuAllocUninit(outN)
	for j := range v {
		if zeros[j] > 0 {
			v[j] = 0
		} else {
			v[j] = prod[j]
		}
	}
	return result(v, outShape, []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		for i, x := range a.Data {
			j := mapAt(i)
			if zeros[j] == 0 {
				grad[i] += g[j] * prod[j] / x
			} else if zeros[j] == 1 && x == 0 {
				grad[i] += g[j] * prod[j]
			}
		}
	})
}

func prodComposed(a *Tensor, axes ...int) *Tensor {
	norm, _ := reduceAxesOrDefault(len(a.Shape), axes)
	sort.Ints(norm)
	out := a
	for i := len(norm) - 1; i >= 0; i-- {
		out = prodComposedAxis(out, norm[i])
	}
	return out
}

func prodComposedAxis(a *Tensor, axis int) *Tensor {
	dim := a.Shape[axis]
	if dim == 0 {
		shape := append([]int(nil), a.Shape...)
		shape[axis] = 1
		ones, err := Ones(shape, a.Device, false)
		if err != nil {
			panic(err)
		}
		ones.ephemeral = true
		ones.execution = a.execution
		return SqueezeAxis(ones, axis)
	}
	acc := Slice(a, axis, 0, 1)
	for k := 1; k < dim; k++ {
		acc = Mul(acc, Slice(a, axis, k, k+1))
	}
	return SqueezeAxis(acc, axis)
}

func MaxAxis(a *Tensor, axis int, keepDim bool) (*Tensor, []int) {
	if !inferenceDevice(a.Device) {
		dispatchBackend("max_axis", a.Device)
	}
	return minMaxAxis(a, axis, keepDim, true)
}

func MinAxis(a *Tensor, axis int, keepDim bool) (*Tensor, []int) {
	if !inferenceDevice(a.Device) {
		dispatchBackend("min_axis", a.Device)
	}
	return minMaxAxis(a, axis, keepDim, false)
}

func minMaxAxis(a *Tensor, axis int, keepDim, findMax bool) (*Tensor, []int) {
	a.assertOpen()
	rank := len(a.Shape)
	axis = normalizeGeneralAxis(rank, axis, "min_max")
	var indices []int
	var out *Tensor
	if inferenceDevice(a.Device) {
		out = Slice(a, axis, 0, 1)
		for k := 1; k < a.Shape[axis]; k++ {
			part := Slice(a, axis, k, k+1)
			if findMax {
				out = Max(out, part)
			} else {
				out = Min(out, part)
			}
		}
	} else {
		if findMax {
			indices, _ = ArgMax(a, axis)
		} else {
			indices, _ = ArgMin(a, axis)
		}
		indexShape := append([]int(nil), a.Shape...)
		indexShape[axis] = 1
		out = Gather(a, axis, indices, indexShape)
	}
	if !keepDim {
		out = SqueezeAxis(out, axis)
	}
	return out, indices
}

func Roll(a *Tensor, shift, axis int) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("roll", a.Device)
	}
	a.assertOpen()
	axis = normalizeGeneralAxis(len(a.Shape), axis, "roll")
	dim := a.Shape[axis]
	if dim == 0 {
		return a
	}
	s := shift % dim
	if s < 0 {
		s += dim
	}
	if s == 0 {
		return a
	}
	cut := dim - s
	return Concat(axis, Slice(a, axis, cut, dim), Slice(a, axis, 0, cut))
}

func diagZeroVec(n int, a *Tensor) *Tensor {
	z, err := Zeros([]int{n}, a.Device, false)
	if err != nil {
		panic(err)
	}
	z.ephemeral = true
	z.execution = a.execution
	return z
}

// Diag constructs a matrix from a 1D vector or extracts a diagonal from a 2D
// matrix, following PyTorch's diagonal offset convention.
func Diag(a *Tensor, diagonal int) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("diag", a.Device)
	}
	a.assertOpen()
	switch len(a.Shape) {
	case 1:
		n := a.Shape[0]
		offset := diagonal
		if offset < 0 {
			offset = -offset
		}
		size := n + offset
		if size == 0 {
			z, err := Zeros([]int{0, 0}, a.Device, false)
			if err != nil {
				panic(err)
			}
			z.ephemeral = true
			z.execution = a.execution
			return z
		}
		rows := make([]*Tensor, size)
		for r := 0; r < size; r++ {
			var i, col int
			if diagonal >= 0 {
				i = r
				col = r + diagonal
			} else {
				i = r + diagonal
				col = i
			}
			valid := i >= 0 && i < n && col >= 0 && col < size
			if !valid {
				rows[r] = Unsqueeze(diagZeroVec(size, a), 0)
				continue
			}
			parts := make([]*Tensor, 0, 3)
			if col > 0 {
				parts = append(parts, diagZeroVec(col, a))
			}
			parts = append(parts, Slice(a, 0, i, i+1))
			if col+1 < size {
				parts = append(parts, diagZeroVec(size-col-1, a))
			}
			rows[r] = Unsqueeze(Concat(0, parts...), 0)
		}
		return Concat(0, rows...)
	case 2:
		rowsN, colsN := a.Shape[0], a.Shape[1]
		startRow, startCol := 0, 0
		if diagonal < 0 {
			startRow = -diagonal
		} else {
			startCol = diagonal
		}
		length := min(rowsN-startRow, colsN-startCol)
		if length < 0 {
			length = 0
		}
		if length == 0 {
			return Reshape(Slice(a, 0, 0, 0), 0)
		}
		entries := make([]*Tensor, length)
		for i := 0; i < length; i++ {
			row := Slice(a, 0, startRow+i, startRow+i+1)
			cell := Slice(row, 1, startCol+i, startCol+i+1)
			entries[i] = Reshape(cell, 1)
		}
		return Concat(0, entries...)
	default:
		panic("autograd: diag requires rank 1 or 2")
	}
}

func Outer(a, b *Tensor) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("outer", a.Device)
	}
	same(a, b)
	if len(a.Shape) != 1 || len(b.Shape) != 1 {
		panic("autograd: outer requires rank-1 inputs")
	}
	return Mul(Reshape(a, a.Shape[0], 1), Reshape(b, 1, b.Shape[0]))
}

func Unbind(a *Tensor, axis int) []*Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("unbind", a.Device)
	}
	a.assertOpen()
	axis = normalizeGeneralAxis(len(a.Shape), axis, "unbind")
	dim := a.Shape[axis]
	out := make([]*Tensor, dim)
	for i := 0; i < dim; i++ {
		out[i] = SqueezeAxis(Slice(a, axis, i, i+1), axis)
	}
	return out
}

func BroadcastTo(a *Tensor, shape ...int) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("broadcast_to", a.Device)
	}
	return Expand(a, shape...)
}
