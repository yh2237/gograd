package autograd

import (
	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/tensor"
)

func storageIndex(flat int, shape, stride []int, offset int) int {
	j := offset
	for axis := len(shape) - 1; axis >= 0; axis-- {
		if shape[axis] == 0 {
			return j
		}
		j += (flat % shape[axis]) * stride[axis]
		flat /= shape[axis]
	}
	return j
}

func viewOverlaps(shape, stride []int) bool {
	if numel(shape) == 0 {
		return false
	}
	type axis struct{ stride, size int }
	axes := make([]axis, 0, len(shape))
	for i, dim := range shape {
		if dim <= 1 {
			continue
		}
		if stride[i] < 0 {
			return true
		}
		axes = append(axes, axis{stride[i], dim})
	}
	for i := 1; i < len(axes); i++ {
		cur := axes[i]
		j := i
		for j > 0 && axes[j-1].stride > cur.stride {
			axes[j] = axes[j-1]
			j--
		}
		axes[j] = cur
	}
	span := 1
	for _, a := range axes {
		if a.stride < span {
			return true
		}
		span += (a.size - 1) * a.stride
	}
	return false
}

func gatherView(dst, src []float32, shape, stride []int, offset int) {
	n := len(shape)
	if n == 0 {
		if len(dst) > 0 {
			dst[0] = src[offset]
		}
		return
	}
	if stride[n-1] == 1 {
		inner := shape[n-1]
		if inner == 0 {
			return
		}
		if n == 1 {
			copy(dst[:inner], src[offset:offset+inner])
			return
		}
		outerDims := n - 1
		coords := make([]int, outerDims)
		at := offset
		for i := 0; i < len(dst); i += inner {
			copy(dst[i:i+inner], src[at:at+inner])
			for k := outerDims - 1; k >= 0; k-- {
				coords[k]++
				at += stride[k]
				if coords[k] < shape[k] {
					break
				}
				at -= coords[k] * stride[k]
				coords[k] = 0
			}
		}
		return
	}
	coords := make([]int, n)
	at := offset
	for i := range dst {
		dst[i] = src[at]
		for k := n - 1; k >= 0; k-- {
			coords[k]++
			at += stride[k]
			if coords[k] < shape[k] {
				break
			}
			at -= coords[k] * stride[k]
			coords[k] = 0
		}
	}
}

func scatterView(dst, src []float32, shape, stride []int, offset int) {
	n := len(shape)
	if n == 0 {
		if len(src) > 0 {
			dst[offset] += src[0]
		}
		return
	}
	if stride[n-1] == 1 {
		inner := shape[n-1]
		if inner == 0 {
			return
		}
		if n == 1 {
			avxAddAccum(dst[offset:offset+inner], src[:inner])
			return
		}
		outerDims := n - 1
		coords := make([]int, outerDims)
		at := offset
		for i := 0; i < len(src); i += inner {
			avxAddAccum(dst[at:at+inner], src[i:i+inner])
			for k := outerDims - 1; k >= 0; k-- {
				coords[k]++
				at += stride[k]
				if coords[k] < shape[k] {
					break
				}
				at -= coords[k] * stride[k]
				coords[k] = 0
			}
		}
		return
	}
	coords := make([]int, n)
	at := offset
	for i := range src {
		dst[at] += src[i]
		for k := n - 1; k >= 0; k-- {
			coords[k]++
			at += stride[k]
			if coords[k] < shape[k] {
				break
			}
			at -= coords[k] * stride[k]
			coords[k] = 0
		}
	}
}

// contiguousBlock reports whether the view's elements are one contiguous run of
// the parent storage starting at Offset. A row slice of a contiguous matrix is
// the common case, and it needs no per-element index computation.
func contiguousBlock(shape, stride []int) bool {
	if len(shape) != len(stride) {
		return false
	}
	expected := 1
	for i := len(shape) - 1; i >= 0; i-- {
		if stride[i] != expected {
			return false
		}
		expected *= shape[i]
	}
	return true
}

// A common attention view swaps the last two axes of contiguous matrices.
// Detect it once and copy tiles without per-element N-D division/modulo.
func lastTwoTranspose(shape, stride []int, offset int) bool {
	n := len(shape)
	if n < 2 || offset != 0 || stride[n-2] != 1 || stride[n-1] != shape[n-2] {
		return false
	}
	expected := shape[n-2] * shape[n-1]
	for i := n - 3; i >= 0; i-- {
		if stride[i] != expected {
			return false
		}
		expected *= shape[i]
	}
	return true
}

func transposeViewCopy(dst, src []float32, shape []int, backward bool) {
	n := len(shape)
	rows, cols := shape[n-2], shape[n-1]
	outer := numel(shape[:n-2])
	if backward {
		// backward: dst[base + c*rows + r] += src[base + r*cols + c]
		// Partition by column tiles so concurrent workers write disjoint rows of dst.
		tiles := (cols + 31) / 32
		parallelForWork(outer*tiles, 32*rows, func(start, end int) {
			for task := start; task < end; task++ {
				o := task / tiles
				c0 := (task % tiles) * 32
				c1 := min(cols, c0+32)
				base := o * rows * cols
				r := 0
				if useCPUAVX2 {
					for ; r+8 <= rows; r += 8 {
						c := c0
						for ; c+8 <= c1; c += 8 {
							transpose8x8AddAVX(&dst[base+c*rows+r], &src[base+r*cols+c], rows, cols)
						}
						for ; c < c1; c++ {
							for rr := r; rr < r+8; rr++ {
								dst[base+c*rows+rr] += src[base+rr*cols+c]
							}
						}
					}
				}
				for ; r < rows; r++ {
					for c := c0; c < c1; c++ {
						dst[base+c*rows+r] += src[base+r*cols+c]
					}
				}
			}
		})
		return
	}
	tiles := (rows + 31) / 32
	parallelForWork(outer*tiles, 32*cols, func(start, end int) {
		for task := start; task < end; task++ {
			o := task / tiles
			r0 := (task % tiles) * 32
			r1 := min(rows, r0+32)
			base := o * rows * cols
			r := r0
			if useCPUAVX2 {
				for ; r+8 <= r1; r += 8 {
					c := 0
					for ; c+8 <= cols; c += 8 {
						transpose8x8AVX(&dst[base+r*cols+c], &src[base+c*rows+r], cols, rows)
					}
					for ; c < cols; c++ {
						for rr := r; rr < r+8; rr++ {
							dst[base+rr*cols+c] = src[base+c*rows+rr]
						}
					}
				}
			}
			for ; r < r1; r++ {
				for c := 0; c < cols; c++ {
					dst[base+r*cols+c] = src[base+c*rows+r]
				}
			}
		}
	})
}
func makeView(a *Tensor, shape, stride []int, offset int) *Tensor {
	a.assertOpen()
	if !inferenceDevice(a.Device) && !a.IsContiguous() {
		panic("autograd: view parent must be contiguous")
	}
	context, req := graphRecording([]*Tensor{a})
	if inferenceDevice(a.Device) && req {
		panic(gpu.ErrInferenceOnly)
	}
	if inferenceDevice(a.Device) {
		if _, err := (gpu.View{Buffer: a.storage.gpuBuffer, Shape: shape, Strides: stride, Offset: offset}).Validate(a.storage.gpuBuffer.Backend()); err != nil {
			panic(err)
		}
	}
	v := &Tensor{Data: a.Data, storage: a.storage.acquire(), outputVersion: a.storage.version.Load(), Shape: append([]int(nil), shape...), Strides: append([]int(nil), stride...), Offset: offset, DType: Float32, Device: a.Device, buf: a.buf, RequiresGrad: req, execution: context, intermediate: true}
	v.attachParents([]*Tensor{a})
	v.shareBF16(a)
	if !req {
		return v
	}
	identity := offset == 0 && numel(shape) == a.Numel() && contiguousBlock(shape, stride)
	if a.Device == tensor.CPU {
		v.backward = func(g []float32) {
			if !a.RequiresGrad {
				return
			}
			if identity {
				a.addGrad(g)
				return
			}
			dx := cpuAlloc(a.Numel())
			switch {
			case contiguousBlock(v.Shape, v.Strides):
				copy(dx[v.Offset:v.Offset+len(g)], g)
			case lastTwoTranspose(v.Shape, v.Strides, v.Offset):
				transposeViewCopy(dx, g, v.Shape, true)
			default:
				scatterView(dx, g, v.Shape, v.Strides, v.Offset)
			}
			a.addGrad(dx)
			cpuRelease(dx)
		}
	} else {
		v.backwardGPU = func(g *cuda.Buffer) {
			if identity {
				a.copyOrAddGradGPU(g, v.Numel())
			} else if dst := a.ensureGradGPU(); dst != nil {
				gpuViewScatter(g, dst, v.Shape, v.Strides, v.Offset)
			}
		}
	}
	return v
}

// Contiguous materializes a view in row-major order. A contiguous tensor is
// returned unchanged. Backward maps the copy's logical gradient to its view.
func (t *Tensor) Contiguous() *Tensor {
	t.assertOpen()
	if inferenceDevice(t.Device) {
		if t.IsContiguous() {
			return t
		}
		return contiguousInference(t)
	}
	useCUDA := dispatchBackend("contiguous", t.Device)
	if t.IsContiguous() {
		return t
	}
	n := t.Numel()
	if !useCUDA {
		v := cpuAllocUninit(n)
		switch {
		case contiguousBlock(t.Shape, t.Strides):
			copy(v, t.Data[t.Offset:t.Offset+n])
		case lastTwoTranspose(t.Shape, t.Strides, t.Offset):
			transposeViewCopy(v, t.Data, t.Shape, false)
		default:
			gatherView(v, t.Data, t.Shape, t.Strides, t.Offset)
		}
		return result(v, append([]int(nil), t.Shape...), []*Tensor{t}, func(g []float32) { t.addGrad(g) })
	}
	out := mustAlloc(n)
	gpuViewGather(t.buf, out, t.Shape, t.Strides, t.Offset)
	res := resultGPU(out, append([]int(nil), t.Shape...), []*Tensor{t}, func(g *cuda.Buffer) {
		t.copyOrAddGradGPU(g, n)
	})
	if executionOptions(t).BF16Autocast && t.currentBF16() != nil {
		shadow := allocBF16(n)
		gpuViewGatherBF16(t.currentBF16(), shadow, t.Shape, t.Strides, t.Offset)
		res.setBF16(shadow)
	}
	return res
}

// Expand broadcasts singleton dimensions without copying storage.
func Expand(a *Tensor, shape ...int) *Tensor {
	dispatchBackend("expand", a.Device)
	if err := validateShape(shape); err != nil {
		panic(err)
	}
	if len(shape) < len(a.Shape) || len(shape) > 6 {
		panic("autograd: expand rank")
	}
	if !inferenceDevice(a.Device) {
		a = a.Contiguous()
	}
	str := make([]int, len(shape))
	pad := len(shape) - len(a.Shape)
	for i, d := range shape {
		old := 1
		if i >= pad {
			old = a.Shape[i-pad]
		}
		if old != d && old != 1 {
			panic("autograd: expand shape")
		}
		if i >= pad && old != 1 {
			str[i] = a.Strides[i-pad]
		}
	}
	offset := 0
	if inferenceDevice(a.Device) {
		offset = a.Offset
	}
	return makeView(a, shape, str, offset)
}
