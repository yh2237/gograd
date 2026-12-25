package autograd

import (
	"fmt"
	"math"
	"sync"
)

// MaxPool2dOptions uses [height,width] pairs. KernelSize is required; zero
// Stride defaults to KernelSize and zero Dilation defaults to [1,1]. Padding
// is symmetric and must not exceed half the kernel size on either axis.
type MaxPool2dOptions struct {
	KernelSize, Stride, Padding, Dilation [2]int
	CeilMode                              bool
}

// AvgPool2dOptions uses [height,width] pairs. Zero Stride defaults to KernelSize.
// Padding counts in the divisor by default; ExcludePad excludes it instead.
// A positive DivisorOverride replaces either divisor. Ceil-mode windows omit
// positions beyond the requested padding even when ExcludePad is false.
type AvgPool2dOptions struct {
	KernelSize, Stride, Padding [2]int
	CeilMode, ExcludePad        bool
	DivisorOverride             int
}

// MaxPool2d pools NCHW input. Padding acts as negative infinity; equal finite
// maxima select the first row-major sample, while NaNs select the last NaN.
func MaxPool2d(x *Tensor, options MaxPool2dOptions) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceMaxPool2d(x, options)
	}
	useCUDA := dispatchBackend("max_pool2d", x.Device)
	x.assertOpen()
	s, err := pool2dShape(x.Shape, options.KernelSize, options.Stride, options.Padding, options.Dilation, options.CeilMode)
	if err != nil {
		panic(err)
	}
	x = x.Contiguous()
	if useCUDA {
		return gpuPool2d(x, s, 0)
	}
	return cpuPool2d(x, s, 0)
}

// AvgPool2d pools NCHW input with zero padding and the requested divisor.
func AvgPool2d(x *Tensor, options AvgPool2dOptions) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceAvgPool2d(x, options)
	}
	useCUDA := dispatchBackend("avg_pool2d", x.Device)
	x.assertOpen()
	s, err := pool2dShape(x.Shape, options.KernelSize, options.Stride, options.Padding, [2]int{1, 1}, options.CeilMode)
	if err != nil {
		panic(err)
	}
	if options.DivisorOverride < 0 || options.DivisorOverride > 1<<31-1 {
		panic("autograd: invalid AvgPool2d divisor override")
	}
	s.excludePad, s.divisor = options.ExcludePad, options.DivisorOverride
	x = x.Contiguous()
	if useCUDA {
		return gpuPool2d(x, s, 1)
	}
	return cpuPool2d(x, s, 1)
}

// AdaptiveAvgPool2d averages NCHW input into a positive [height,width] size.
// Non-divisible bins overlap; output dimensions may exceed the input dimensions.
func AdaptiveAvgPool2d(x *Tensor, outputSize [2]int) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceAdaptiveAvgPool2d(x, outputSize)
	}
	useCUDA := dispatchBackend("adaptive_avg_pool2d", x.Device)
	x.assertOpen()
	s, err := adaptivePool2dShape(x.Shape, outputSize)
	if err != nil {
		panic(err)
	}
	x = x.Contiguous()
	if useCUDA {
		return gpuPool2d(x, s, 2)
	}
	return cpuPool2d(x, s, 2)
}

// Pooling layers have no parameters or train/eval state and compose directly
// through TensorLayer/Sequential.
type MaxPool2dLayer struct{ Options MaxPool2dOptions }

func (l MaxPool2dLayer) Forward(x *Tensor) *Tensor { return MaxPool2d(x, l.Options) }

type AvgPool2dLayer struct{ Options AvgPool2dOptions }

func (l AvgPool2dLayer) Forward(x *Tensor) *Tensor { return AvgPool2d(x, l.Options) }

type AdaptiveAvgPool2dLayer struct{ OutputSize [2]int }

func (l AdaptiveAvgPool2dLayer) Forward(x *Tensor) *Tensor { return AdaptiveAvgPool2d(x, l.OutputSize) }

type pool2dSpec struct {
	batch, channels, h, w, oh, ow     int
	kernel, stride, padding, dilation [2]int
	excludePad                        bool
	divisor                           int
}

func pool2dElements(shape []int) error {
	const limit = 1<<31 - 1
	n := 1
	for _, d := range shape {
		if d < 1 || d > limit || n > limit/d {
			return fmt.Errorf("autograd: invalid or oversized pooling shape %v", shape)
		}
		n *= d
	}
	return nil
}

func adaptivePool2dShape(shape []int, output [2]int) (pool2dSpec, error) {
	s := pool2dSpec{}
	if len(shape) != 4 {
		return s, fmt.Errorf("autograd: pooling requires NCHW rank-four input")
	}
	if err := pool2dElements(shape); err != nil {
		return s, err
	}
	s.batch, s.channels, s.h, s.w = shape[0], shape[1], shape[2], shape[3]
	s.oh, s.ow = output[0], output[1]
	return s, pool2dElements(s.outputShape())
}

// Go truncates negative integer division toward zero; pooling requires floor.
func poolFloor(n, d int64) int64 {
	if n < 0 {
		return -((-n + d - 1) / d)
	}
	return n / d
}

func pool2dShape(shape []int, kernel, stride, padding, dilation [2]int, ceil bool) (pool2dSpec, error) {
	s, err := adaptivePool2dShape(shape, [2]int{1, 1})
	if err != nil {
		return s, err
	}
	if stride == [2]int{} {
		stride = kernel
	}
	if dilation == [2]int{} {
		dilation = [2]int{1, 1}
	}
	s.kernel, s.stride, s.padding, s.dilation = kernel, stride, padding, dilation
	output := [2]int{}
	for axis, input := range []int{s.h, s.w} {
		k, st, p, d := int64(kernel[axis]), int64(stride[axis]), int64(padding[axis]), int64(dilation[axis])
		if k < 1 || k > 1<<31-1 || st < 1 || st > 1<<31-1 || d < 1 || d > 1<<31-1 || p < 0 || p > k/2 {
			return s, fmt.Errorf("autograd: invalid pooling kernel, stride, padding or dilation")
		}
		numerator := int64(input) + 2*p - d*(k-1) - 1
		if ceil {
			numerator += st - 1
		}
		dim := poolFloor(numerator, st) + 1
		if ceil && (dim-1)*st >= int64(input)+p {
			dim--
		}
		if dim < 1 || dim > 1<<31-1 {
			return s, fmt.Errorf("autograd: pooling output is empty or oversized")
		}
		output[axis] = int(dim)
	}
	s.oh, s.ow = output[0], output[1]
	return s, pool2dElements(s.outputShape())
}

func (s pool2dSpec) outputShape() []int { return []int{s.batch, s.channels, s.oh, s.ow} }

// Bounds are clipped before conversion back to int so dilated windows and
// adaptive products remain safe even near the common signed 32-bit limit.
func (s pool2dSpec) window(y, x, kind int) (hs, he, ws, we, dh, dw int, divisor float32) {
	var start, end [2]int64
	steps := [2]int64{1, 1}
	area := int64(1)
	for axis, position := range []int{y, x} {
		input, output := s.h, s.oh
		if axis == 1 {
			input, output = s.w, s.ow
		}
		if kind == 2 {
			start[axis] = int64(position) * int64(input) / int64(output)
			end[axis] = (int64(position+1)*int64(input) + int64(output) - 1) / int64(output)
		} else {
			st, p, k, d := int64(s.stride[axis]), int64(s.padding[axis]), int64(s.kernel[axis]), int64(s.dilation[axis])
			start[axis] = int64(position)*st - p
			end[axis] = start[axis] + (k-1)*d + 1
			if kind == 0 {
				steps[axis] = d
				if start[axis] < 0 {
					start[axis] += ((-start[axis] + d - 1) / d) * d
				}
			} else {
				end[axis] = min(end[axis], int64(input)+p)
				if !s.excludePad {
					area *= end[axis] - start[axis]
				}
				start[axis] = max(start[axis], 0)
			}
			end[axis] = min(end[axis], int64(input))
			if kind == 0 {
				start[axis] = min(start[axis], int64(input))
				end[axis] = max(end[axis], 0)
			}
		}
		if kind == 2 || s.excludePad {
			area *= end[axis] - start[axis]
		}
	}
	if s.divisor != 0 {
		area = int64(s.divisor)
	}
	return int(start[0]), int(end[0]), int(start[1]), int(end[1]), int(steps[0]), int(steps[1]), float32(area)
}

type poolWindow struct {
	hs, he, ws, we, dh, dw int
	divisor                float32
}

type poolWindowKey struct {
	inH, inW, outH, outW int
	kH, kW, sH, sW       int
	pH, pW, dH, dW       int
	kind                 int
	excludePad           bool
	divisor              int
}

var (
	poolWindowMu    sync.RWMutex
	poolWindowCache = make(map[poolWindowKey][]poolWindow)
)

func (s pool2dSpec) windows(kind int) []poolWindow {
	key := poolWindowKey{
		inH: s.h, inW: s.w, outH: s.oh, outW: s.ow,
		kH: s.kernel[0], kW: s.kernel[1],
		sH: s.stride[0], sW: s.stride[1],
		pH: s.padding[0], pW: s.padding[1],
		dH: s.dilation[0], dW: s.dilation[1],
		kind: kind, excludePad: s.excludePad, divisor: s.divisor,
	}
	poolWindowMu.RLock()
	windows := poolWindowCache[key]
	poolWindowMu.RUnlock()
	if windows != nil {
		return windows
	}
	windows = make([]poolWindow, s.oh*s.ow)
	for y := 0; y < s.oh; y++ {
		for x := 0; x < s.ow; x++ {
			hs, he, ws, we, dh, dw, divisor := s.window(y, x, kind)
			windows[y*s.ow+x] = poolWindow{hs, he, ws, we, dh, dw, divisor}
		}
	}
	poolWindowMu.Lock()
	if existing := poolWindowCache[key]; existing != nil {
		windows = existing
	} else {
		if len(poolWindowCache) >= 256 {
			clear(poolWindowCache)
		}
		poolWindowCache[key] = windows
	}
	poolWindowMu.Unlock()
	return windows
}

func cpuPool2d(x *Tensor, s pool2dSpec, kind int) *Tensor {
	spatial := s.oh * s.ow
	planeSize := s.h * s.w
	planes := s.batch * s.channels
	n := planes * spatial
	windows := s.windows(kind)
	out := cpuAllocUninit(n)
	var indices []int
	_, recording := graphRecording([]*Tensor{x})
	if kind == 0 && recording {
		indices = make([]int, n)
	}
	workPerItem := max(1, planeSize/spatial)
	parallelForWork(n, workPerItem, func(start, end int) {
		plane, position := start/spatial, start%spatial
		planeBase := plane * planeSize
		if kind == 0 {
			for i := start; i < end; i++ {
				w := windows[position]
				value := float32(math.Inf(-1))
				index := -1
				for h := int64(w.hs); h < int64(w.he); h += int64(w.dh) {
					row := planeBase + int(h)*s.w
					for q := int64(w.ws); q < int64(w.we); q += int64(w.dw) {
						p := row + int(q)
						v := x.Data[p]
						if index < 0 || v > value || v != v {
							value, index = v, p
						}
					}
				}
				out[i] = value
				if indices != nil {
					indices[i] = index
				}
				position++
				if position == spatial {
					position = 0
					planeBase += planeSize
				}
			}
			return
		}
		for i := start; i < end; i++ {
			w := windows[position]
			var value float32
			for h := w.hs; h < w.he; h++ {
				row := planeBase + h*s.w
				for q := w.ws; q < w.we; q++ {
					value += x.Data[row+q]
				}
			}
			out[i] = value / w.divisor
			position++
			if position == spatial {
				position = 0
				planeBase += planeSize
			}
		}
	})
	return result(out, s.outputShape(), []*Tensor{x}, func(g []float32) {
		dx := x.ensureGradCPU()
		if dx == nil {
			return
		}
		// Overlapping windows in a plane accumulate serially; planes are disjoint.
		if kind == 0 {
			parallelForWork(planes, spatial, func(startPlane, endPlane int) {
				for plane := startPlane; plane < endPlane; plane++ {
					base := plane * spatial
					for position, index := range indices[base : base+spatial] {
						if index >= 0 {
							dx[index] += g[base+position]
						}
					}
				}
			})
			return
		}
		parallelForWork(planes, spatial*workPerItem, func(startPlane, endPlane int) {
			for plane := startPlane; plane < endPlane; plane++ {
				base := plane * spatial
				planeBase := plane * planeSize
				for position, w := range windows {
					v := g[base+position] / w.divisor
					for h := w.hs; h < w.he; h++ {
						row := planeBase + h*s.w
						for q := w.ws; q < w.we; q++ {
							dx[row+q] += v
						}
					}
				}
			}
		})
	})
}
