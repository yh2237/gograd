package autograd

import (
	"fmt"
	"runtime"
	"sync"

	"github.com/yh2237/gograd/tensor"
)

// Conv2dOptions specifies a zero-padded cross-correlation. Pairs are
// [height,width]; Padding is applied symmetrically on each axis. An all-zero
// Stride or Dilation defaults to [1,1], and Groups defaults to 1.
type Conv2dOptions struct {
	Stride, Padding, Dilation [2]int
	Groups                    int
}

func (o Conv2dOptions) normalized() (Conv2dOptions, error) {
	if o.Stride == [2]int{} {
		o.Stride = [2]int{1, 1}
	}
	if o.Dilation == [2]int{} {
		o.Dilation = [2]int{1, 1}
	}
	if o.Groups == 0 {
		o.Groups = 1
	}
	const maxDim = 1<<31 - 1
	for i := 0; i < 2; i++ {
		if o.Stride[i] < 1 || o.Stride[i] > maxDim || o.Dilation[i] < 1 || o.Dilation[i] > maxDim || o.Padding[i] < 0 || o.Padding[i] > maxDim {
			return o, fmt.Errorf("autograd: invalid Conv2d stride, padding or dilation")
		}
	}
	if o.Groups < 1 || o.Groups > maxDim {
		return o, fmt.Errorf("autograd: invalid Conv2d groups")
	}
	return o, nil
}

// Conv2d uses NCHW input and PyTorch [out,in/groups,kH,kW] weights. Bias may
// be nil. Both devices use tiled im2col + GEMM; backward recomputes each tile
// rather than retaining a full lowered input. Even and rectangular kernels,
// strided/dilated convolution, groups and depthwise multipliers are supported.
func Conv2d(x, w, b *Tensor, options Conv2dOptions) *Tensor {
	if x == nil || w == nil {
		panic("autograd: Conv2d requires input and weight")
	}
	if inferenceDevice(x.Device) {
		return inferenceConv2d(x, w, b, options)
	}
	useCUDA := dispatchBackend("conv2d", x.Device)
	same(x, w, b)
	spec, err := conv2dShape(x.Shape, w.Shape, options)
	if err != nil {
		panic(err)
	}
	if b != nil && (len(b.Shape) != 1 || b.Shape[0] != spec.co) {
		panic("autograd: Conv2d bias must have shape [out_channels]")
	}
	x, w = x.Contiguous(), w.Contiguous()
	parents := []*Tensor{x, w}
	if b != nil {
		b = b.Contiguous()
		parents = append(parents, b)
	}
	if useCUDA {
		return gpuConv2d(x, w, b, spec, parents)
	}
	return cpuConv2d(x, w, b, spec, parents)
}

type conv2dSpec struct {
	batch, ci, h, width, co, kh, kw, oh, ow int
	options                                 Conv2dOptions
}

// Reject overflowing dimensions before allocating or passing CUDA int indices.
// The same limits apply on both devices so backend selection is transparent.
func conv2dProduct(shape ...int) (int, error) {
	const limit = 1<<31 - 1
	n := 1
	for _, d := range shape {
		if d < 1 || d > limit || n > limit/d {
			return 0, fmt.Errorf("autograd: invalid or oversized Conv2d dimensions %v", shape)
		}
		n *= d
	}
	return n, nil
}

func conv2dShape(xs, ws []int, o Conv2dOptions) (conv2dSpec, error) {
	s := conv2dSpec{}
	var err error
	if s.options, err = o.normalized(); err != nil {
		return s, err
	}
	if len(xs) != 4 || len(ws) != 4 {
		return s, fmt.Errorf("autograd: Conv2d expects rank-four input and weight")
	}
	if _, err = conv2dProduct(xs...); err != nil {
		return s, err
	}
	if _, err = conv2dProduct(ws...); err != nil {
		return s, err
	}
	s.batch, s.ci, s.h, s.width = xs[0], xs[1], xs[2], xs[3]
	s.co, s.kh, s.kw = ws[0], ws[2], ws[3]
	groups := s.options.Groups
	if s.ci%groups != 0 || s.co%groups != 0 || ws[1] != s.ci/groups {
		return s, fmt.Errorf("autograd: Conv2d channels/weight do not match groups")
	}
	for axis, input := range []int{s.h, s.width} {
		kernel := ws[axis+2]
		numerator := int64(input) + 2*int64(s.options.Padding[axis]) - int64(s.options.Dilation[axis])*int64(kernel-1) - 1
		if numerator < 0 {
			return s, fmt.Errorf("autograd: Conv2d effective kernel exceeds padded input")
		}
		dim := numerator/int64(s.options.Stride[axis]) + 1
		if dim > 1<<31-1 {
			return s, fmt.Errorf("autograd: oversized Conv2d output")
		}
		if axis == 0 {
			s.oh = int(dim)
		} else {
			s.ow = int(dim)
		}
	}
	_, err = conv2dProduct(s.outputShape()...)
	return s, err
}

func (s conv2dSpec) outputShape() []int { return []int{s.batch, s.co, s.oh, s.ow} }
func (s conv2dSpec) depth() int         { return s.ci / s.options.Groups * s.kh * s.kw }
func (s conv2dSpec) outChannels() int   { return s.co / s.options.Groups }

// At most 4 MiB for the pair of tile matrices, apart from a single column
// when the kernel itself exceeds that budget. Backward uses a second pair.
func (s conv2dSpec) tileColumns() int {
	return min(s.oh*s.ow, max(1, min(512, (4<<20)/4/(s.depth()+s.outChannels()))))
}

// Lower a single batch/group, depth-major so output is already in NCHW order.
// Each output row is walked in runs that stay inside one input row, so the
// division and modulo happen once per row instead of once per element.
func (s conv2dSpec) columns(dst, input []float32, batch, group, start, count int) {
	ci := s.ci / s.options.Groups
	strideY, strideX := s.options.Stride[0], s.options.Stride[1]
	padY, padX := s.options.Padding[0], s.options.Padding[1]
	dilY, dilX := s.options.Dilation[0], s.options.Dilation[1]
	for d := 0; d < s.depth(); d++ {
		channel, tap := d/(s.kh*s.kw), d%(s.kh*s.kw)
		ky, kx := tap/s.kw, tap%s.kw
		base := ((batch*s.ci + group*ci + channel) * s.h) * s.width
		row := dst[d*count : (d+1)*count]
		for j := 0; j < count; {
			p := start + j
			run := min(count-j, s.ow-p%s.ow)
			y := (p/s.ow)*strideY - padY + ky*dilY
			if y < 0 || y >= s.h {
				clear(row[j : j+run])
				j += run
				continue
			}
			x0 := (p%s.ow)*strideX - padX + kx*dilX
			source := input[base+y*s.width:]
			if strideX == 1 {
				lo, hi := max(0, -x0), min(run, s.width-x0)
				if hi < lo {
					hi = lo
				}
				if lo > 0 {
					clear(row[j : j+lo])
				}
				if hi < run {
					clear(row[j+hi : j+run])
				}
				if hi > lo {
					copy(row[j+lo:j+hi], source[x0+lo:x0+hi])
				}
			} else {
				for k := 0; k < run; k++ {
					x := x0 + k*strideX
					if x >= 0 && x < s.width {
						row[j+k] = source[x]
					} else {
						row[j+k] = 0
					}
				}
			}
			j += run
		}
	}
}

func (s conv2dSpec) scatterColumns(dx, cols []float32, batch, group, start, count int) {
	ci := s.ci / s.options.Groups
	strideY, strideX := s.options.Stride[0], s.options.Stride[1]
	padY, padX := s.options.Padding[0], s.options.Padding[1]
	dilY, dilX := s.options.Dilation[0], s.options.Dilation[1]
	for d := 0; d < s.depth(); d++ {
		channel, tap := d/(s.kh*s.kw), d%(s.kh*s.kw)
		ky, kx := tap/s.kw, tap%s.kw
		base := ((batch*s.ci + group*ci + channel) * s.h) * s.width
		row := cols[d*count : (d+1)*count]
		for j := 0; j < count; {
			p := start + j
			run := min(count-j, s.ow-p%s.ow)
			y := (p/s.ow)*strideY - padY + ky*dilY
			if y < 0 || y >= s.h {
				j += run
				continue
			}
			x0 := (p%s.ow)*strideX - padX + kx*dilX
			target := dx[base+y*s.width:]
			if strideX == 1 {
				lo, hi := max(0, -x0), min(run, s.width-x0)
				if hi > lo {
					avxAddAccum(target[x0+lo:x0+hi], row[j+lo:j+hi])
				}
			} else {
				for k := 0; k < run; k++ {
					x := x0 + k*strideX
					if x >= 0 && x < s.width {
						target[x] += row[j+k]
					}
				}
			}
			j += run
		}
	}
}

func addConv2dBias(dst, bias []float32, spatial int) {
	for o := 0; o < len(bias); o++ {
		bv := bias[o]
		row := dst[o*spatial : (o+1)*spatial]
		k := 0
		if useCPUAVX2 && spatial >= 8 {
			addScalarAVX(&row[0], &row[0], spatial, bv)
			k = spatial &^ 7
		}
		for ; k < spatial; k++ {
			row[k] += bv
		}
	}
}

func cpuConv2d(x, w, b *Tensor, s conv2dSpec, parents []*Tensor) *Tensor {
	depth, co, spatial, tile := s.depth(), s.outChannels(), s.oh*s.ow, s.tileColumns()
	groups := s.options.Groups
	pointwise := s.kh == 1 && s.kw == 1 && s.options.Stride == [2]int{1, 1} && s.options.Padding == [2]int{0, 0}
	out := cpuAllocUninit(numel(s.outputShape()))
	totalItems := s.batch * groups
	maxProcs := runtime.GOMAXPROCS(0)
	outerWorkers := min(maxProcs, totalItems)
	gemmWorkers := max(1, maxProcs/max(1, outerWorkers))

	runForward := func(startItem, endItem int) {
		var cols, values []float32
		if !pointwise {
			cols = cpuAllocUninit(depth * tile)
			if spatial > tile {
				values = cpuAllocUninit(co * tile)
				defer cpuRelease(values)
			}
			defer cpuRelease(cols)
		}
		for item := startItem; item < endItem; item++ {
			n, group := item/groups, item%groups
			weight := w.Data[group*co*depth : (group+1)*co*depth]
			if pointwise {
				xBase := (n*s.ci + group*depth) * spatial
				yBase := (n*s.co + group*co) * spatial
				ySlice := out[yBase : yBase+co*spatial]
				tensor.SGEMMOpWorkers(ySlice, weight, x.Data[xBase:xBase+depth*spatial], co, spatial, depth, false, false, gemmWorkers)
				if b != nil {
					for o := 0; o < co; o++ {
						bv := b.Data[group*co+o]
						dst := ySlice[o*spatial : (o+1)*spatial]
						k := 0
						if useCPUAVX2 && spatial >= 8 {
							addScalarAVX(&dst[0], &dst[0], spatial, bv)
							k = spatial &^ 7
						}
						for ; k < spatial; k++ {
							dst[k] += bv
						}
					}
				}
				continue
			}
			yBase := (n*s.co + group*co) * spatial
			if spatial <= tile {
				dst := out[yBase : yBase+co*spatial]
				s.columns(cols[:depth*spatial], x.Data, n, group, 0, spatial)
				tensor.SGEMMOpWorkers(dst, weight, cols[:depth*spatial], co, spatial, depth, false, false, gemmWorkers)
				if b != nil {
					addConv2dBias(dst, b.Data[group*co:(group+1)*co], spatial)
				}
				continue
			}
			for start := 0; start < spatial; start += tile {
				count := min(tile, spatial-start)
				s.columns(cols[:depth*count], x.Data, n, group, start, count)
				tensor.SGEMMOpWorkers(values[:co*count], weight, cols[:depth*count], co, count, depth, false, false, gemmWorkers)
				for o := 0; o < co; o++ {
					channel := group*co + o
					base := yBase + o*spatial + start
					src := values[o*count : (o+1)*count]
					dst := out[base : base+count]
					if b != nil {
						bv := b.Data[channel]
						k := 0
						if useCPUAVX2 && count >= 8 {
							addScalarAVX(&dst[0], &src[0], count, bv)
							k = count &^ 7
						}
						for ; k < count; k++ {
							dst[k] = src[k] + bv
						}
					} else {
						copy(dst, src)
					}
				}
			}
		}
	}
	if outerWorkers <= 1 {
		runForward(0, totalItems)
	} else {
		var wg sync.WaitGroup
		for worker := 0; worker < outerWorkers; worker++ {
			startItem := totalItems * worker / outerWorkers
			endItem := totalItems * (worker + 1) / outerWorkers
			wg.Add(1)
			go func() {
				defer wg.Done()
				runForward(startItem, endItem)
			}()
		}
		wg.Wait()
	}

	return result(out, s.outputShape(), parents, func(g []float32) {
		dx := x.ensureGradCPU()
		dw := w.ensureGradCPU()
		var db []float32
		if b != nil {
			db = b.ensureGradCPU()
		}
		if dx != nil || dw != nil {
			var dwMu sync.Mutex
			runBackward := func(startItem, endItem int) {
				var cols, upstream, partial, localDW, dxTmp []float32
				if !pointwise {
					cols = cpuAllocUninit(depth * tile)
					if spatial > tile {
						upstream = cpuAllocUninit(co * tile)
						defer cpuRelease(upstream)
					}
					defer cpuRelease(cols)
				}
				if pointwise && dx != nil {
					dxTmp = cpuAllocUninit(depth * spatial)
					defer cpuRelease(dxTmp)
				}
				if dw != nil {
					partial = cpuAllocUninit(co * depth)
					defer cpuRelease(partial)
					if outerWorkers > 1 {
						localDW = cpuAlloc(w.Numel())
						defer cpuRelease(localDW)
					}
				}
				for item := startItem; item < endItem; item++ {
					n, group := item/groups, item%groups
					offset := group * co * depth
					if pointwise {
						xBase := (n*s.ci + group*depth) * spatial
						gBase := (n*s.co + group*co) * spatial
						gSlice := g[gBase : gBase+co*spatial]
						if dw != nil {
							tensor.SGEMMOpWorkers(partial, gSlice, x.Data[xBase:xBase+depth*spatial], co, depth, spatial, false, true, gemmWorkers)
							if localDW != nil {
								avxAddAccum(localDW[offset:offset+co*depth], partial)
							} else {
								avxAddAccum(dw[offset:offset+co*depth], partial)
							}
						}
						if dx != nil {
							tensor.SGEMMOpWorkers(dxTmp, w.Data[offset:offset+co*depth], gSlice, depth, spatial, co, true, false, gemmWorkers)
							avxAddAccum(dx[xBase:xBase+depth*spatial], dxTmp)
						}
						continue
					}
					if spatial <= tile {
						gBase := (n*s.co + group*co) * spatial
						gSlice := g[gBase : gBase+co*spatial]
						if dw != nil {
							s.columns(cols[:depth*spatial], x.Data, n, group, 0, spatial)
							tensor.SGEMMOpWorkers(partial, gSlice, cols[:depth*spatial], co, depth, spatial, false, true, gemmWorkers)
							if localDW != nil {
								avxAddAccum(localDW[offset:offset+co*depth], partial)
							} else {
								avxAddAccum(dw[offset:offset+co*depth], partial)
							}
						}
						if dx != nil {
							tensor.SGEMMOpWorkers(cols[:depth*spatial], w.Data[offset:offset+co*depth], gSlice, depth, spatial, co, true, false, gemmWorkers)
							s.scatterColumns(dx, cols[:depth*spatial], n, group, 0, spatial)
						}
						continue
					}
					for start := 0; start < spatial; start += tile {
						count := min(tile, spatial-start)
						for o := 0; o < co; o++ {
							base := (n*s.co+group*co+o)*spatial + start
							copy(upstream[o*count:(o+1)*count], g[base:base+count])
						}
						if dw != nil {
							s.columns(cols[:depth*count], x.Data, n, group, start, count)
							tensor.SGEMMOpWorkers(partial, upstream[:co*count], cols[:depth*count], co, depth, count, false, true, gemmWorkers)
							if localDW != nil {
								avxAddAccum(localDW[offset:offset+co*depth], partial)
							} else {
								avxAddAccum(dw[offset:offset+co*depth], partial)
							}
						}
						if dx != nil {
							tensor.SGEMMOpWorkers(cols[:depth*count], w.Data[offset:offset+co*depth], upstream[:co*count], depth, count, co, true, false, gemmWorkers)
							s.scatterColumns(dx, cols[:depth*count], n, group, start, count)
						}
					}
				}
				if localDW != nil {
					dwMu.Lock()
					avxAddAccum(dw, localDW)
					dwMu.Unlock()
				}
			}
			if outerWorkers <= 1 {
				runBackward(0, totalItems)
			} else {
				var wg sync.WaitGroup
				for worker := 0; worker < outerWorkers; worker++ {
					startItem := totalItems * worker / outerWorkers
					endItem := totalItems * (worker + 1) / outerWorkers
					wg.Add(1)
					go func() {
						defer wg.Done()
						runBackward(startItem, endItem)
					}()
				}
				wg.Wait()
			}
		}
		if db != nil {
			parallelForWork(s.co, s.batch*spatial, func(startCh, endCh int) {
				for o := startCh; o < endCh; o++ {
					var sum float32
					for n := 0; n < s.batch; n++ {
						sl := g[(n*s.co+o)*spatial : (n*s.co+o+1)*spatial]
						k := 0
						if useCPUAVX2 && spatial >= 8 {
							sum += sumAVX(&sl[0], spatial)
							k = spatial &^ 7
						}
						for ; k < spatial; k++ {
							sum += sl[k]
						}
					}
					db[o] += sum
				}
			})
		}
	})
}
