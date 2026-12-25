package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sync"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

// ConvTranspose2dOptions specifies transposed convolution with symmetric
// padding/output padding and [height,width] pairs. Zero Stride or Dilation
// defaults to [1,1] and zero Groups defaults to 1.
type ConvTranspose2dOptions struct {
	Stride, Padding, OutputPadding, Dilation [2]int
	Groups                                   int
}

func (o ConvTranspose2dOptions) normalized() (ConvTranspose2dOptions, error) {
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
		if o.Stride[i] < 1 || o.Stride[i] > maxDim || o.Dilation[i] < 1 || o.Dilation[i] > maxDim ||
			o.Padding[i] < 0 || o.Padding[i] > maxDim || o.OutputPadding[i] < 0 || o.OutputPadding[i] > maxDim {
			return o, fmt.Errorf("autograd: invalid ConvTranspose2d stride, padding, output padding or dilation")
		}
		if o.OutputPadding[i] >= max(o.Stride[i], o.Dilation[i]) {
			return o, fmt.Errorf("autograd: ConvTranspose2d output padding must be smaller than stride or dilation")
		}
	}
	if o.Groups < 1 || o.Groups > maxDim {
		return o, fmt.Errorf("autograd: invalid ConvTranspose2d groups")
	}
	return o, nil
}

type convTranspose2dSpec struct {
	batch, inC, h, w         int
	outC, kh, kw, outH, outW int
	inPerGroup, outPerGroup  int
	options                  ConvTranspose2dOptions
}

func convTranspose2dShape(xs, ws []int, o ConvTranspose2dOptions) (convTranspose2dSpec, error) {
	s := convTranspose2dSpec{}
	var err error
	if s.options, err = o.normalized(); err != nil {
		return s, err
	}
	if len(xs) != 4 || len(ws) != 4 {
		return s, fmt.Errorf("autograd: ConvTranspose2d expects rank-four input and weight")
	}
	if _, err = conv2dProduct(xs...); err != nil {
		return s, err
	}
	if _, err = conv2dProduct(ws...); err != nil {
		return s, err
	}
	s.batch, s.inC, s.h, s.w = xs[0], xs[1], xs[2], xs[3]
	if ws[0] != s.inC || s.inC%s.options.Groups != 0 {
		return s, fmt.Errorf("autograd: ConvTranspose2d input channels/weight mismatch")
	}
	s.outPerGroup, s.kh, s.kw = ws[1], ws[2], ws[3]
	if int64(s.outPerGroup)*int64(s.options.Groups) > 1<<31-1 {
		return s, fmt.Errorf("autograd: oversized ConvTranspose2d output channels")
	}
	s.outC = s.outPerGroup * s.options.Groups
	s.inPerGroup = s.inC / s.options.Groups
	for axis, input := range []int{s.h, s.w} {
		kernel := ws[axis+2]
		dim := (int64(input)-1)*int64(s.options.Stride[axis]) - 2*int64(s.options.Padding[axis]) +
			int64(s.options.Dilation[axis])*(int64(kernel)-1) + int64(s.options.OutputPadding[axis]) + 1
		if dim < 1 || dim > 1<<31-1 {
			return s, fmt.Errorf("autograd: invalid or oversized ConvTranspose2d output")
		}
		if axis == 0 {
			s.outH = int(dim)
		} else {
			s.outW = int(dim)
		}
	}
	if _, err = conv2dProduct(s.outputShape()...); err != nil {
		return s, err
	}
	return s, nil
}

func (s convTranspose2dSpec) outputShape() []int { return []int{s.batch, s.outC, s.outH, s.outW} }

func ConvTranspose2d(x, w, bias *Tensor, opts ConvTranspose2dOptions) *Tensor {
	if x == nil || w == nil {
		panic("autograd: ConvTranspose2d requires input and weight")
	}
	useCUDA := dispatchBackend("conv_transpose2d", x.Device)
	if bias != nil {
		same(x, w, bias)
	} else {
		same(x, w)
	}
	spec, err := convTranspose2dShape(x.Shape, w.Shape, opts)
	if err != nil {
		panic(err)
	}
	if bias != nil && (len(bias.Shape) != 1 || bias.Shape[0] != spec.outC) {
		panic("autograd: ConvTranspose2d bias must have shape [out_channels]")
	}
	x, w = x.Contiguous(), w.Contiguous()
	if bias != nil {
		bias = bias.Contiguous()
	}
	if useCUDA {
		return gpuConvTranspose2d(x, w, bias, spec)
	}
	return cpuConvTranspose2d(x, w, bias, spec)
}

func convTranspose2dMeta(s convTranspose2dSpec) [17]int32 {
	return [17]int32{int32(s.inC), int32(s.h), int32(s.w), int32(s.outC), int32(s.kh), int32(s.kw),
		int32(s.outH), int32(s.outW), int32(s.inPerGroup), int32(s.outPerGroup), int32(s.options.Groups),
		int32(s.options.Stride[0]), int32(s.options.Stride[1]), int32(s.options.Padding[0]), int32(s.options.Padding[1]),
		int32(s.options.Dilation[0]), int32(s.options.Dilation[1])}
}

func gpuConvTranspose2d(x, w, bias *Tensor, s convTranspose2dSpec) *Tensor {
	spatialIn := s.h * s.w
	spatialOut := s.outH * s.outW
	dRows := s.outPerGroup * s.kh * s.kw
	outCount := numel(s.outputShape())
	meta := convTranspose2dMeta(s)
	out := mustAlloc(outCount)
	if outCount > 0 {
		if err := out.Memset(0, out.Size()); err != nil {
			panic(err)
		}
	}
	var cols *cuda.Buffer
	if dRows*spatialIn > 0 {
		cols = mustAlloc(dRows * spatialIn)
		defer cols.Free()
	}
	for n := 0; n < s.batch; n++ {
		for group := 0; group < s.options.Groups; group++ {
			if cols != nil {
				xGroup := ptr(x.buf) + uintptr((n*s.inC+group*s.inPerGroup)*spatialIn*4)
				wGroup := ptr(w.buf) + uintptr(group*s.inPerGroup*dRows*4)
				colsPtr := ptr(cols)
				timedGPU("ct2d_forward_sgemm", func() error {
					return blas().SgemmRowMajorTransposeA(dRows, spatialIn, s.inPerGroup, 1, wGroup, dRows, xGroup, spatialIn, 0, colsPtr, spatialIn)
				})
				cp, op := colsPtr, ptr(out)
				nn, gg, count := int32(n), int32(group), int32(dRows*spatialIn)
				extraLaunch("ct2d_col2im", dRows*spatialIn, unsafe.Pointer(&cp), unsafe.Pointer(&op), unsafe.Pointer(&meta),
					unsafe.Pointer(&nn), unsafe.Pointer(&gg), unsafe.Pointer(&count))
			}
		}
	}
	if bias != nil && outCount > 0 {
		op, bp := ptr(out), ptr(bias.buf)
		total, oc, spatial := int32(outCount), int32(s.outC), int32(spatialOut)
		extraLaunch("ct2d_add_bias", outCount, unsafe.Pointer(&op), unsafe.Pointer(&bp),
			unsafe.Pointer(&total), unsafe.Pointer(&oc), unsafe.Pointer(&spatial))
	}
	parents := []*Tensor{x, w}
	if bias != nil {
		parents = append(parents, bias)
	}
	return resultGPU(out, s.outputShape(), parents, func(g *cuda.Buffer) {
		dxBuf := x.ensureGradGPU()
		dwBuf := w.ensureGradGPU()
		var dbBuf *cuda.Buffer
		if bias != nil {
			dbBuf = bias.ensureGradGPU()
		}
		var dcols *cuda.Buffer
		if (dxBuf != nil || dwBuf != nil) && dRows*spatialIn > 0 {
			dcols = mustAlloc(dRows * spatialIn)
			defer dcols.Free()
		}
		gp := ptr(g)
		for n := 0; n < s.batch; n++ {
			for group := 0; group < s.options.Groups; group++ {
				if dcols == nil {
					continue
				}
				dp := ptr(dcols)
				nn, gg, count := int32(n), int32(group), int32(dRows*spatialIn)
				extraLaunch("ct2d_im2col", dRows*spatialIn, unsafe.Pointer(&gp), unsafe.Pointer(&dp), unsafe.Pointer(&meta),
					unsafe.Pointer(&nn), unsafe.Pointer(&gg), unsafe.Pointer(&count))
				if dwBuf != nil {
					xGroup := ptr(x.buf) + uintptr((n*s.inC+group*s.inPerGroup)*spatialIn*4)
					dwGroup := ptr(dwBuf) + uintptr(group*s.inPerGroup*dRows*4)
					timedGPU("ct2d_dw_sgemm", func() error {
						return blas().SgemmRowMajorNT(s.inPerGroup, dRows, spatialIn, 1, xGroup, spatialIn, dp, spatialIn, 1, dwGroup, dRows)
					})
				}
				if dxBuf != nil {
					wGroup := ptr(w.buf) + uintptr(group*s.inPerGroup*dRows*4)
					dxGroup := ptr(dxBuf) + uintptr((n*s.inC+group*s.inPerGroup)*spatialIn*4)
					timedGPU("ct2d_dx_sgemm", func() error {
						return blas().SgemmRowMajor(s.inPerGroup, spatialIn, dRows, 1, wGroup, dRows, dp, spatialIn, 1, dxGroup, spatialIn)
					})
				}
			}
		}
		if dbBuf != nil && s.outC > 0 {
			dp := ptr(dbBuf)
			batch, oc, spatial := int32(s.batch), int32(s.outC), int32(spatialOut)
			extraLaunchGrid("ct2d_bias_grad", [3]int{s.outC, 1, 1}, [3]int{256, 1, 1},
				unsafe.Pointer(&gp), unsafe.Pointer(&dp), unsafe.Pointer(&batch), unsafe.Pointer(&oc), unsafe.Pointer(&spatial))
		}
	})
}

func cpuConvTranspose2d(x, w, bias *Tensor, s convTranspose2dSpec) *Tensor {
	xd, wd := x.Data, w.Data
	var bd []float32
	if bias != nil {
		bd = bias.Data
	}
	out := cpuAllocUninit(numel(s.outputShape()))
	spatialIn := s.h * s.w
	spatialOut := s.outH * s.outW
	dRows := s.outPerGroup * s.kh * s.kw
	groups := s.options.Groups
	totalItems := s.batch * groups
	maxProcs := runtime.GOMAXPROCS(0)
	outerWorkers := min(maxProcs, totalItems)
	gemmWorkers := max(1, maxProcs/max(1, outerWorkers))
	strideY, strideX := s.options.Stride[0], s.options.Stride[1]
	padY, padX := s.options.Padding[0], s.options.Padding[1]
	dilY, dilX := s.options.Dilation[0], s.options.Dilation[1]

	runForward := func(startItem, endItem int) {
		cols := cpuAllocUninit(dRows * spatialIn)
		defer cpuRelease(cols)
		for item := startItem; item < endItem; item++ {
			n, group := item/groups, item%groups
			outBase := (n*s.outC + group*s.outPerGroup) * spatialOut
			outGroup := out[outBase : outBase+s.outPerGroup*spatialOut]
			if bd != nil {
				biasBase := group * s.outPerGroup
				for oc := 0; oc < s.outPerGroup; oc++ {
					dst := outGroup[oc*spatialOut : (oc+1)*spatialOut]
					bv := bd[biasBase+oc]
					for i := range dst {
						dst[i] = bv
					}
				}
			} else {
				clear(outGroup)
			}
			xBase := (n*s.inC + group*s.inPerGroup) * spatialIn
			xGroup := xd[xBase : xBase+s.inPerGroup*spatialIn]
			wOffset := group * s.inPerGroup * dRows
			wGroup := wd[wOffset : wOffset+s.inPerGroup*dRows]
			tensor.SGEMMOpWorkers(cols[:dRows*spatialIn], wGroup, xGroup, dRows, spatialIn, s.inPerGroup, true, false, gemmWorkers)
			for oc := 0; oc < s.outPerGroup; oc++ {
				dst := outGroup[oc*spatialOut : (oc+1)*spatialOut]
				for kh := 0; kh < s.kh; kh++ {
					ohBase := -padY + kh*dilY
					for kw := 0; kw < s.kw; kw++ {
						owBase := -padX + kw*dilX
						row := cols[((oc*s.kh+kh)*s.kw+kw)*spatialIn : ((oc*s.kh+kh)*s.kw+kw+1)*spatialIn]
						for ih := 0; ih < s.h; ih++ {
							oh := ih*strideY + ohBase
							if oh < 0 || oh >= s.outH {
								continue
							}
							dstRow := dst[oh*s.outW : (oh+1)*s.outW]
							srcRow := row[ih*s.w : (ih+1)*s.w]
							if strideX == 1 {
								lo := max(0, -owBase)
								hi := min(s.w, s.outW-owBase)
								if hi > lo {
									avxAddAccum(dstRow[owBase+lo:owBase+hi], srcRow[lo:hi])
								}
							} else {
								for iw := 0; iw < s.w; iw++ {
									ow := iw*strideX + owBase
									if ow >= 0 && ow < s.outW {
										dstRow[ow] += srcRow[iw]
									}
								}
							}
						}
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

	parents := []*Tensor{x, w}
	if bias != nil {
		parents = append(parents, bias)
	}
	return result(out, s.outputShape(), parents, func(g []float32) {
		if x.RequiresGrad || w.RequiresGrad {
			var dx, dw []float32
			if x.RequiresGrad {
				dx = cpuAllocUninit(len(xd))
			}
			if w.RequiresGrad {
				dw = cpuAlloc(len(wd))
			}
			var dwMu sync.Mutex
			runBackward := func(startItem, endItem int) {
				cols := cpuAllocUninit(dRows * spatialIn)
				defer cpuRelease(cols)
				var partial, localDW []float32
				if dw != nil {
					partial = cpuAllocUninit(s.inPerGroup * dRows)
					defer cpuRelease(partial)
					if outerWorkers > 1 {
						localDW = cpuAlloc(len(wd))
						defer cpuRelease(localDW)
					}
				}
				for item := startItem; item < endItem; item++ {
					n, group := item/groups, item%groups
					gBase := (n*s.outC + group*s.outPerGroup) * spatialOut
					gGroup := g[gBase : gBase+s.outPerGroup*spatialOut]
					for oc := 0; oc < s.outPerGroup; oc++ {
						gChan := gGroup[oc*spatialOut : (oc+1)*spatialOut]
						for kh := 0; kh < s.kh; kh++ {
							ohBase := -padY + kh*dilY
							for kw := 0; kw < s.kw; kw++ {
								owBase := -padX + kw*dilX
								row := cols[((oc*s.kh+kh)*s.kw+kw)*spatialIn : ((oc*s.kh+kh)*s.kw+kw+1)*spatialIn]
								for ih := 0; ih < s.h; ih++ {
									dstRow := row[ih*s.w : (ih+1)*s.w]
									oh := ih*strideY + ohBase
									if oh < 0 || oh >= s.outH {
										clear(dstRow)
										continue
									}
									gRow := gChan[oh*s.outW : (oh+1)*s.outW]
									if strideX == 1 {
										lo := max(0, -owBase)
										hi := min(s.w, s.outW-owBase)
										if hi > lo {
											if lo > 0 {
												clear(dstRow[:lo])
											}
											copy(dstRow[lo:hi], gRow[owBase+lo:owBase+hi])
											if hi < s.w {
												clear(dstRow[hi:])
											}
										} else {
											clear(dstRow)
										}
									} else {
										for iw := 0; iw < s.w; iw++ {
											ow := iw*strideX + owBase
											if ow >= 0 && ow < s.outW {
												dstRow[iw] = gRow[ow]
											} else {
												dstRow[iw] = 0
											}
										}
									}
								}
							}
						}
					}
					xBase := (n*s.inC + group*s.inPerGroup) * spatialIn
					xGroup := xd[xBase : xBase+s.inPerGroup*spatialIn]
					wOffset := group * s.inPerGroup * dRows
					wGroup := wd[wOffset : wOffset+s.inPerGroup*dRows]
					if dx != nil {
						dxSlice := dx[xBase : xBase+s.inPerGroup*spatialIn]
						tensor.SGEMMOpWorkers(dxSlice, wGroup, cols[:dRows*spatialIn], s.inPerGroup, spatialIn, dRows, false, false, gemmWorkers)
					}
					if dw != nil {
						tensor.SGEMMOpWorkers(partial, xGroup, cols[:dRows*spatialIn], s.inPerGroup, dRows, spatialIn, false, true, gemmWorkers)
						if localDW != nil {
							avxAddAccum(localDW[wOffset:wOffset+s.inPerGroup*dRows], partial)
						} else {
							avxAddAccum(dw[wOffset:wOffset+s.inPerGroup*dRows], partial)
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
			if dx != nil {
				x.addGradPooled(dx)
			}
			if dw != nil {
				w.addGradPooled(dw)
			}
		}
		if bias != nil && bias.RequiresGrad {
			db := cpuAllocUninit(s.outC)
			parallelForWork(s.outC, s.batch*s.outH*s.outW, func(startCh, endCh int) {
				for oc := startCh; oc < endCh; oc++ {
					var sum float32
					for n := 0; n < s.batch; n++ {
						for oh := 0; oh < s.outH; oh++ {
							row := g[((n*s.outC+oc)*s.outH+oh)*s.outW : ((n*s.outC+oc)*s.outH+oh+1)*s.outW]
							k := 0
							if useCPUAVX2 && len(row) >= 8 {
								sum += sumAVX(&row[0], len(row))
								k = len(row) &^ 7
							}
							for ; k < len(row); k++ {
								sum += row[k]
							}
						}
					}
					db[oc] = sum
				}
			})
			bias.addGradPooled(db)
		}
	})
}

// ConvTranspose2dLayer is a transposed convolution with PyTorch-layout
// [inC, outC/groups, kH, kW] weights and named weight/bias state.
type ConvTranspose2dLayer struct {
	Module       Module
	Weight, Bias *Tensor
	Options      ConvTranspose2dOptions
}

func NewConvTranspose2dLayer(inC, outC int, kernel [2]int, opts ConvTranspose2dOptions, bias bool, device tensor.Device) (*ConvTranspose2dLayer, error) {
	o, err := opts.normalized()
	if err != nil {
		return nil, err
	}
	if inC < 1 || outC < 1 || inC%o.Groups != 0 || outC%o.Groups != 0 || kernel[0] < 1 || kernel[1] < 1 {
		return nil, fmt.Errorf("autograd: invalid ConvTranspose2dLayer dimensions or groups")
	}
	shape := []int{inC, outC / o.Groups, kernel[0], kernel[1]}
	if _, err = conv2dProduct(shape...); err != nil {
		return nil, err
	}
	bound := 1 / math.Sqrt(float64((outC/o.Groups)*kernel[0]*kernel[1]))
	rng := rand.New(rand.NewSource(1))
	init := func(int) float32 { return float32((rng.Float64()*2 - 1) * bound) }
	w, err := layerParameter(shape, device, init)
	if err != nil {
		return nil, err
	}
	l := &ConvTranspose2dLayer{Weight: w, Options: o}
	l.Module.Parameters = []Parameter{{"weight", w}}
	if bias {
		l.Bias, err = layerParameter([]int{outC}, device, init)
		if err != nil {
			w.Close()
			return nil, err
		}
		l.Module.Parameters = append(l.Module.Parameters, Parameter{"bias", l.Bias})
	}
	return l, nil
}

func (l *ConvTranspose2dLayer) StateModule() *Module { return &l.Module }
func (l *ConvTranspose2dLayer) Train(training bool)  { l.Module.Train(training) }
func (l *ConvTranspose2dLayer) Forward(x *Tensor) *Tensor {
	return ConvTranspose2d(x, l.Weight, l.Bias, l.Options)
}
