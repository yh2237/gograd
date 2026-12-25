package autograd

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

// Triu keeps the upper triangular part of the last two axes.
func Triu(a *Tensor, diagonal int) *Tensor {
	useCUDA := dispatchBackend("triu", a.Device)
	return triangular(a, diagonal, true, useCUDA)
}

// Tril keeps the lower triangular part of the last two axes.
func Tril(a *Tensor, diagonal int) *Tensor {
	useCUDA := dispatchBackend("tril", a.Device)
	return triangular(a, diagonal, false, useCUDA)
}

func triangular(a *Tensor, diagonal int, upper, useCUDA bool) *Tensor {
	rank := len(a.Shape)
	if rank < 2 {
		panic("autograd: triangular operation requires rank >= 2")
	}
	rows, cols := a.Shape[rank-2], a.Shape[rank-1]
	batch := numel(a.Shape[:rank-2])
	rowCount := batch * rows
	n := a.Numel()
	kept := func(r, c int) bool {
		if upper {
			return c-r >= diagonal
		}
		return c-r <= diagonal
	}
	if useCUDA {
		cond := make([]bool, n)
		i := 0
		for b := 0; b < batch; b++ {
			for r := 0; r < rows; r++ {
				for c := 0; c < cols; c++ {
					cond[i] = kept(r, c)
					i++
				}
			}
		}
		zeros, err := ZerosLike(a, false)
		if err != nil {
			panic(err)
		}
		zeros.ephemeral = true
		zeros.execution = a.execution
		return Where(cond, a, zeros)
	}
	ac := a.Contiguous()
	out := cpuAllocUninit(n)
	parallelFor(rowCount, func(start, end int) {
		for rowIdx := start; rowIdx < end; rowIdx++ {
			r := rowIdx % rows
			base := rowIdx * cols
			for c := 0; c < cols; c++ {
				if kept(r, c) {
					out[base+c] = ac.Data[base+c]
				} else {
					out[base+c] = 0
				}
			}
		}
	})
	return result(out, slices.Clone(ac.Shape), []*Tensor{ac}, func(g []float32) {
		dx := ac.ensureGradCPU()
		if dx == nil {
			return
		}
		parallelFor(rowCount, func(start, end int) {
			for rowIdx := start; rowIdx < end; rowIdx++ {
				r := rowIdx % rows
				base := rowIdx * cols
				for c := 0; c < cols; c++ {
					if kept(r, c) {
						dx[base+c] += g[base+c]
					}
				}
			}
		})
	})
}

// OneHot returns a float32 tensor of shape [shape..., numClasses] with 1 at
// each index position.
func OneHot(indices []int, shape []int, numClasses int, device tensor.Device) (*Tensor, error) {
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	if numClasses < 1 {
		return nil, fmt.Errorf("autograd: one_hot numClasses must be positive")
	}
	count := numel(shape)
	if len(indices) != count {
		return nil, fmt.Errorf("autograd: one_hot indices length %d does not match shape", len(indices))
	}
	outShape := append(append([]int(nil), shape...), numClasses)
	data := make([]float32, count*numClasses)
	for i, idx := range indices {
		if idx < 0 || idx >= numClasses {
			return nil, fmt.Errorf("autograd: one_hot index %d out of range [0, %d)", idx, numClasses)
		}
		data[i*numClasses+idx] = 1
	}
	return New(data, outShape, device, false)
}

func scatterLayout(a, src *Tensor, axis int, indices []int, indexShape []int, op string) (int, []int) {
	rank := len(a.Shape)
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		panic("autograd: invalid " + op + " axis")
	}
	if len(indexShape) != rank || !slices.Equal(src.Shape, indexShape) {
		panic("autograd: " + op + " shape mismatch")
	}
	for d, dim := range indexShape {
		if dim < 0 {
			panic("autograd: " + op + " negative index shape")
		}
		if d != axis && dim > a.Shape[d] {
			panic("autograd: " + op + " shape mismatch on non-scatter axis")
		}
	}
	if len(indices) != numel(indexShape) {
		panic("autograd: " + op + " indices length mismatch")
	}
	dim := a.Shape[axis]
	for _, id := range indices {
		if id < 0 || id >= dim {
			panic("autograd: " + op + " index out of range")
		}
	}
	return axis, strides(indexShape)
}

func scatterDstOffset(pos int, indexShape, srcStrides, dstStrides []int, axis int, indices []int) int {
	dst := 0
	for d, dim := range indexShape {
		var coord int
		if d == axis {
			coord = indices[pos]
		} else if dim > 1 {
			coord = (pos / srcStrides[d]) % dim
		}
		dst += coord * dstStrides[d]
	}
	return dst
}

const scatterMaxRank = 16

type scatterDeviceSpec struct {
	Axis, Rank      int32
	IShape, DStride [scatterMaxRank]int32
}

func scatterDeviceMeta(a *Tensor, axis int, indexShape []int) scatterDeviceSpec {
	if len(a.Shape) > scatterMaxRank {
		panic("autograd: CUDA scatter rank exceeds 16")
	}
	spec := scatterDeviceSpec{Axis: int32(axis), Rank: int32(len(a.Shape))}
	dstStrides := strides(a.Shape)
	for d := range a.Shape {
		spec.IShape[d] = int32(indexShape[d])
		spec.DStride[d] = int32(dstStrides[d])
	}
	return spec
}

func uploadScatterIndices(indices []int) *cuda.Buffer {
	buf := mustAlloc(len(indices))
	if len(indices) == 0 {
		return buf
	}
	values := make([]int32, len(indices))
	for i, v := range indices {
		if v < 0 || v > math.MaxInt32 {
			buf.Free()
			panic("autograd: scatter index out of int32 range")
		}
		values[i] = int32(v)
	}
	if err := buf.CopyFromHost(unsafe.Slice((*byte)(unsafe.Pointer(&values[0])), len(values)*4)); err != nil {
		buf.Free()
		panic(err)
	}
	return buf
}

func gpuScatter(a, src *Tensor, axis int, indices []int, indexShape []int) *Tensor {
	n, pcount := a.Numel(), len(indices)
	out := mustAlloc(n)
	winner := mustAlloc(n)
	if n > 0 {
		if err := winner.Memset(0xff, winner.Size()); err != nil {
			panic(err)
		}
	}
	idxBuf := uploadScatterIndices(indices)
	spec := scatterDeviceMeta(a, axis, indexShape)
	ip, wp, ap, sp, op := ptr(idxBuf), ptr(winner), ptr(a.buf), ptr(src.buf), ptr(out)
	p32, n32 := int32(pcount), int32(n)
	extraLaunch("scatter_mark", pcount, unsafe.Pointer(&ip), unsafe.Pointer(&wp), unsafe.Pointer(&spec), unsafe.Pointer(&p32))
	extraLaunch("scatter_pick", n, unsafe.Pointer(&ap), unsafe.Pointer(&sp), unsafe.Pointer(&wp), unsafe.Pointer(&op), unsafe.Pointer(&n32))
	r := resultGPU(out, slices.Clone(a.Shape), []*Tensor{a, src}, func(g *cuda.Buffer) {
		gp := ptr(g)
		if da := a.ensureGradGPU(); da != nil {
			dap := ptr(da)
			extraLaunch("scatter_bwd_a", n, unsafe.Pointer(&gp), unsafe.Pointer(&wp), unsafe.Pointer(&dap), unsafe.Pointer(&n32))
		}
		if ds := src.ensureGradGPU(); ds != nil {
			dsp := ptr(ds)
			extraLaunch("scatter_bwd_src", n, unsafe.Pointer(&gp), unsafe.Pointer(&wp), unsafe.Pointer(&dsp), unsafe.Pointer(&n32))
		}
	})
	if r.RequiresGrad {
		r.aux = []*cuda.Buffer{winner}
		idxBuf.Free()
	} else {
		winner.Free()
		idxBuf.Free()
	}
	return r
}

func gpuScatterAddIndex(a, src *Tensor, axis int, indices []int, indexShape []int) *Tensor {
	n, pcount := a.Numel(), len(indices)
	out := mustAlloc(n)
	idxBuf := uploadScatterIndices(indices)
	spec := scatterDeviceMeta(a, axis, indexShape)
	ap, op, sp, ip := ptr(a.buf), ptr(out), ptr(src.buf), ptr(idxBuf)
	n32, p32 := int32(n), int32(pcount)
	extraLaunch("scatter_add_copy", n, unsafe.Pointer(&ap), unsafe.Pointer(&op), unsafe.Pointer(&n32))
	extraLaunch("scatter_add_at", pcount, unsafe.Pointer(&sp), unsafe.Pointer(&ip), unsafe.Pointer(&op), unsafe.Pointer(&spec), unsafe.Pointer(&p32))
	r := resultGPU(out, slices.Clone(a.Shape), []*Tensor{a, src}, func(g *cuda.Buffer) {
		gp := ptr(g)
		if da := a.ensureGradGPU(); da != nil {
			dap := ptr(da)
			extraLaunch("scatter_add_b", n, unsafe.Pointer(&gp), unsafe.Pointer(&dap), unsafe.Pointer(&n32))
		}
		if ds := src.ensureGradGPU(); ds != nil {
			dsp := ptr(ds)
			extraLaunch("scatter_add_b_src", pcount, unsafe.Pointer(&gp), unsafe.Pointer(&ip), unsafe.Pointer(&dsp), unsafe.Pointer(&spec), unsafe.Pointer(&p32))
		}
	})
	if r.RequiresGrad {
		r.aux = []*cuda.Buffer{idxBuf}
	} else {
		idxBuf.Free()
	}
	return r
}

// Scatter overwrites entries of a with src at indices along axis.
func Scatter(a *Tensor, axis int, indices []int, indexShape []int, src *Tensor) *Tensor {
	same(a, src)
	useCUDA := dispatchBackend("scatter", a.Device)
	axis, srcStrides := scatterLayout(a, src, axis, indices, indexShape, "scatter")
	a, src = a.Contiguous(), src.Contiguous()
	if useCUDA {
		return gpuScatter(a, src, axis, indices, indexShape)
	}
	idx := slices.Clone(indices)
	n := a.Numel()
	out := cpuAllocUninit(n)
	copy(out, a.Data)
	winner := make([]int, n)
	for i := range winner {
		winner[i] = -1
	}
	for p := 0; p < len(idx); p++ {
		dst := scatterDstOffset(p, indexShape, srcStrides, a.Strides, axis, idx)
		out[dst] = src.Data[p]
		winner[dst] = p
	}
	return result(out, slices.Clone(a.Shape), []*Tensor{a, src}, func(g []float32) {
		if da := a.ensureGradCPU(); da != nil {
			for dst := 0; dst < n; dst++ {
				if winner[dst] < 0 {
					da[dst] += g[dst]
				}
			}
		}
		if ds := src.ensureGradCPU(); ds != nil {
			for dst := 0; dst < n; dst++ {
				if p := winner[dst]; p >= 0 {
					ds[p] += g[dst]
				}
			}
		}
	})
}

// ScatterAddIndex adds src to a at indices along axis. The existing ScatterAdd
// occupies the four-argument name, so this indexShape-aware variant keeps a
// distinct symbol.
func ScatterAddIndex(a *Tensor, axis int, indices []int, indexShape []int, src *Tensor) *Tensor {
	same(a, src)
	useCUDA := dispatchBackend("scatter_add", a.Device)
	axis, srcStrides := scatterLayout(a, src, axis, indices, indexShape, "scatter_add")
	a, src = a.Contiguous(), src.Contiguous()
	if useCUDA {
		return gpuScatterAddIndex(a, src, axis, indices, indexShape)
	}
	idx := slices.Clone(indices)
	n := a.Numel()
	out := cpuAllocUninit(n)
	copy(out, a.Data)
	dsts := make([]int, len(idx))
	for p := range idx {
		dst := scatterDstOffset(p, indexShape, srcStrides, a.Strides, axis, idx)
		dsts[p] = dst
		out[dst] += src.Data[p]
	}
	return result(out, slices.Clone(a.Shape), []*Tensor{a, src}, func(g []float32) {
		if a.RequiresGrad {
			a.addGrad(g)
		}
		if ds := src.ensureGradCPU(); ds != nil {
			for p, dst := range dsts {
				ds[p] += g[dst]
			}
		}
	})
}

// ArgSort returns stable sorted indices along axis with a.Shape as a flat
// row-major slice. It is non-differentiable.
func ArgSort(a *Tensor, axis int, descending bool) []int {
	a.assertOpen()
	rank := len(a.Shape)
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		panic("autograd: invalid argsort axis")
	}
	data, temp, err := tensorReadData(a)
	if err != nil {
		panic(err)
	}
	if temp != nil {
		defer temp.Close()
	}
	outer := numel(a.Shape[:axis])
	dim := a.Shape[axis]
	inner := numel(a.Shape[axis+1:])
	indices := make([]int, len(data))
	order := make([]int, dim)
	for o := 0; o < outer; o++ {
		for in := 0; in < inner; in++ {
			for i := range order {
				order[i] = i
			}
			sort.SliceStable(order, func(i, j int) bool {
				vi := data[(o*dim+order[i])*inner+in]
				vj := data[(o*dim+order[j])*inner+in]
				if descending {
					return vi > vj
				}
				return vi < vj
			})
			for p := 0; p < dim; p++ {
				indices[(o*dim+p)*inner+in] = order[p]
			}
		}
	}
	return indices
}
