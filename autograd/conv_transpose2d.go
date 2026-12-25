package autograd

import (
	"fmt"
	"math"
	"math/rand"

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
	if useCUDA {
		panic("autograd: ConvTranspose2d unsupported on CUDA")
	}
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
	return cpuConvTranspose2d(x, w, bias, spec)
}

func cpuConvTranspose2d(x, w, bias *Tensor, s convTranspose2dSpec) *Tensor {
	xd, wd := x.Data, w.Data
	var bd []float32
	if bias != nil {
		bd = bias.Data
	}
	out := cpuAllocUninit(s.batch * s.outC * s.outH * s.outW)
	totalRows := s.batch * s.outC * s.outH
	rowWork := max(1, s.outW*s.inPerGroup*s.kh*s.kw)
	parallelForWork(totalRows, rowWork, func(startRow, endRow int) {
		for row := startRow; row < endRow; row++ {
			n := row / (s.outC * s.outH)
			rem := row % (s.outC * s.outH)
			oc := rem / s.outH
			oh := rem % s.outH
			group := oc / s.outPerGroup
			ocLocal := oc % s.outPerGroup
			inBase := group * s.inPerGroup
			biasValue := float32(0)
			if bd != nil {
				biasValue = bd[oc]
			}
			dst := out[row*s.outW : (row+1)*s.outW]
			for ow := 0; ow < s.outW; ow++ {
				sum := biasValue
				for kh := 0; kh < s.kh; kh++ {
					yNum := oh + s.options.Padding[0] - kh*s.options.Dilation[0]
					if yNum < 0 || yNum%s.options.Stride[0] != 0 {
						continue
					}
					ih := yNum / s.options.Stride[0]
					if ih >= s.h {
						continue
					}
					for kw := 0; kw < s.kw; kw++ {
						xNum := ow + s.options.Padding[1] - kw*s.options.Dilation[1]
						if xNum < 0 || xNum%s.options.Stride[1] != 0 {
							continue
						}
						iw := xNum / s.options.Stride[1]
						if iw >= s.w {
							continue
						}
						xOffset := ((n*s.inC+inBase)*s.h+ih)*s.w + iw
						wOffset := ((inBase*s.outPerGroup+ocLocal)*s.kh+kh)*s.kw + kw
						for icLocal := 0; icLocal < s.inPerGroup; icLocal++ {
							xv := xd[xOffset+icLocal*s.h*s.w]
							wv := wd[wOffset+icLocal*s.outPerGroup*s.kh*s.kw]
							sum += xv * wv
						}
					}
				}
				dst[ow] = sum
			}
		}
	})
	parents := []*Tensor{x, w}
	if bias != nil {
		parents = append(parents, bias)
	}
	return result(out, s.outputShape(), parents, func(g []float32) {
		if x.RequiresGrad {
			dx := cpuAllocUninit(len(xd))
			parallelForWork(s.batch*s.inC*s.h, max(1, s.w*s.kh*s.kw*s.outPerGroup), func(startRow, endRow int) {
				for row := startRow; row < endRow; row++ {
					n := row / (s.inC * s.h)
					rem := row % (s.inC * s.h)
					ic := rem / s.h
					ih := rem % s.h
					group := ic / s.inPerGroup
					outBase := group * s.outPerGroup
					dst := dx[row*s.w : (row+1)*s.w]
					for iw := 0; iw < s.w; iw++ {
						var sum float32
						for kh := 0; kh < s.kh; kh++ {
							oh := ih*s.options.Stride[0] - s.options.Padding[0] + kh*s.options.Dilation[0]
							if oh < 0 || oh >= s.outH {
								continue
							}
							for kw := 0; kw < s.kw; kw++ {
								ow := iw*s.options.Stride[1] - s.options.Padding[1] + kw*s.options.Dilation[1]
								if ow < 0 || ow >= s.outW {
									continue
								}
								wOffset := ((ic*s.outPerGroup)*s.kh+kh)*s.kw + kw
								for ocLocal := 0; ocLocal < s.outPerGroup; ocLocal++ {
									oc := outBase + ocLocal
									gv := g[((n*s.outC+oc)*s.outH+oh)*s.outW+ow]
									wv := wd[wOffset+ocLocal*s.kh*s.kw]
									sum += gv * wv
								}
							}
						}
						dst[iw] = sum
					}
				}
			})
			x.addGradPooled(dx)
		}
		if w.RequiresGrad {
			dw := cpuAllocUninit(len(wd))
			parallelForWork(len(dw), s.batch*s.h*s.w, func(start, end int) {
				for idx := start; idx < end; idx++ {
					kw := idx % s.kw
					t := idx / s.kw
					kh := t % s.kh
					t /= s.kh
					ocLocal := t % s.outPerGroup
					ic := t / s.outPerGroup
					group := ic / s.inPerGroup
					oc := group*s.outPerGroup + ocLocal
					var sum float32
					for n := 0; n < s.batch; n++ {
						for ih := 0; ih < s.h; ih++ {
							oh := ih*s.options.Stride[0] - s.options.Padding[0] + kh*s.options.Dilation[0]
							if oh < 0 || oh >= s.outH {
								continue
							}
							gRow := g[((n*s.outC+oc)*s.outH+oh)*s.outW:]
							xRow := xd[((n*s.inC+ic)*s.h+ih)*s.w:]
							for iw := 0; iw < s.w; iw++ {
								ow := iw*s.options.Stride[1] - s.options.Padding[1] + kw*s.options.Dilation[1]
								if ow < 0 || ow >= s.outW {
									continue
								}
								sum += gRow[ow] * xRow[iw]
							}
						}
					}
					dw[idx] = sum
				}
			})
			w.addGradPooled(dw)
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
