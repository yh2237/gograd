package autograd

import (
	"math"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

type convTranspose2dRefResult struct {
	y, dx, dw, db []float32
}

func referenceConvTranspose2d(x, w, b, up []float32, xs, ws []int, opts ConvTranspose2dOptions) convTranspose2dRefResult {
	o, err := opts.normalized()
	if err != nil {
		panic(err)
	}
	batch, inC, h, width := xs[0], xs[1], xs[2], xs[3]
	outPerGroup, kh, kw := ws[1], ws[2], ws[3]
	outC := outPerGroup * o.Groups
	inPerGroup := inC / o.Groups
	outH := (h-1)*o.Stride[0] - 2*o.Padding[0] + o.Dilation[0]*(kh-1) + o.OutputPadding[0] + 1
	outW := (width-1)*o.Stride[1] - 2*o.Padding[1] + o.Dilation[1]*(kw-1) + o.OutputPadding[1] + 1
	outNumel := batch * outC * outH * outW
	res := convTranspose2dRefResult{
		y:  make([]float32, outNumel),
		dx: make([]float32, len(x)),
		dw: make([]float32, len(w)),
		db: make([]float32, outC),
	}
	if b != nil {
		for n := 0; n < batch; n++ {
			for oc := 0; oc < outC; oc++ {
				base := (n*outC + oc) * outH * outW
				for i := base; i < base+outH*outW; i++ {
					res.y[i] = b[oc]
				}
			}
		}
	}
	for n := 0; n < batch; n++ {
		for ic := 0; ic < inC; ic++ {
			group := ic / inPerGroup
			for ih := 0; ih < h; ih++ {
				for iw := 0; iw < width; iw++ {
					xIdx := ((n*inC+ic)*h+ih)*width + iw
					xv := x[xIdx]
					for ocLocal := 0; ocLocal < outPerGroup; ocLocal++ {
						oc := group*outPerGroup + ocLocal
						for ky := 0; ky < kh; ky++ {
							oh := ih*o.Stride[0] - o.Padding[0] + ky*o.Dilation[0]
							if oh < 0 || oh >= outH {
								continue
							}
							for kx := 0; kx < kw; kx++ {
								ow := iw*o.Stride[1] - o.Padding[1] + kx*o.Dilation[1]
								if ow < 0 || ow >= outW {
									continue
								}
								wIdx := ((ic*outPerGroup+ocLocal)*kh+ky)*kw + kx
								yIdx := ((n*outC+oc)*outH+oh)*outW + ow
								res.y[yIdx] += xv * w[wIdx]
								if up != nil {
									gv := up[yIdx]
									res.dx[xIdx] += gv * w[wIdx]
									res.dw[wIdx] += gv * xv
								}
							}
						}
					}
				}
			}
		}
	}
	if up != nil && b != nil {
		for n := 0; n < batch; n++ {
			for oc := 0; oc < outC; oc++ {
				base := (n*outC + oc) * outH * outW
				var sum float32
				for i := base; i < base+outH*outW; i++ {
					sum += up[i]
				}
				res.db[oc] += sum
			}
		}
	}
	return res
}

func convTranspose2dValues(n int, seed float64) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(math.Sin(float64(i+1)*seed)) * .4
	}
	return v
}

func TestConvTranspose2dParity(t *testing.T) {
	cases := []struct {
		name    string
		xShape  []int
		wShape  []int
		bias    bool
		options ConvTranspose2dOptions
	}{
		{
			"basic-groups",
			[]int{2, 4, 3, 4},
			[]int{4, 3, 2, 3},
			true,
			ConvTranspose2dOptions{Groups: 2},
		},
		{
			"stride-output-padding",
			[]int{1, 2, 3, 2},
			[]int{2, 3, 2, 2},
			true,
			ConvTranspose2dOptions{Stride: [2]int{2, 2}, Padding: [2]int{1, 0}, OutputPadding: [2]int{1, 0}},
		},
		{
			"dilated-strided",
			[]int{2, 2, 4, 3},
			[]int{2, 2, 2, 3},
			false,
			ConvTranspose2dOptions{
				Stride:        [2]int{2, 3},
				Padding:       [2]int{1, 1},
				OutputPadding: [2]int{1, 2},
				Dilation:      [2]int{2, 1},
			},
		},
		{
			"groups-depthwise",
			[]int{1, 4, 2, 3},
			[]int{4, 1, 3, 2},
			true,
			ConvTranspose2dOptions{Groups: 4, Padding: [2]int{1, 0}},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			xv := convTranspose2dValues(numel(tc.xShape), .31)
			wv := convTranspose2dValues(numel(tc.wShape), .23)
			var bv []float32
			if tc.bias {
				bv = convTranspose2dValues(tc.wShape[1]*func() int {
					g := tc.options.Groups
					if g == 0 {
						g = 1
					}
					return g
				}(), .17)
			}
			o, err := tc.options.normalized()
			if err != nil {
				t.Fatal(err)
			}
			outH := (tc.xShape[2]-1)*o.Stride[0] - 2*o.Padding[0] + o.Dilation[0]*(tc.wShape[2]-1) + o.OutputPadding[0] + 1
			outW := (tc.xShape[3]-1)*o.Stride[1] - 2*o.Padding[1] + o.Dilation[1]*(tc.wShape[3]-1) + o.OutputPadding[1] + 1
			outC := tc.wShape[1] * o.Groups
			yShape := []int{tc.xShape[0], outC, outH, outW}
			up := convTranspose2dValues(numel(yShape), .47)
			want := referenceConvTranspose2d(xv, wv, bv, up, tc.xShape, tc.wShape, tc.options)

			x := conv2dTestTensor(t, xv, tc.xShape, tensor.CPU, true)
			w := conv2dTestTensor(t, wv, tc.wShape, tensor.CPU, true)
			var b *Tensor
			if tc.bias {
				b = conv2dTestTensor(t, bv, []int{len(bv)}, tensor.CPU, true)
			}
			y := ConvTranspose2d(x, w, b, tc.options)
			if len(y.Shape) != 4 || !slices.Equal(y.Shape, yShape) {
				t.Fatalf("shape %v want %v", y.Shape, yShape)
			}
			conv2dClose(t, "output", conv2dHost(t, y, false), want.y, 1e-5, 1e-5)
			upstream := conv2dTestTensor(t, up, yShape, tensor.CPU, false)
			loss := weightedSum(y, upstream)
			if err := loss.Backward(); err != nil {
				t.Fatal(err)
			}
			conv2dClose(t, "dx", conv2dHost(t, x, true), want.dx, 2e-5, 2e-5)
			conv2dClose(t, "dw", conv2dHost(t, w, true), want.dw, 2e-5, 2e-5)
			if b != nil {
				conv2dClose(t, "db", conv2dHost(t, b, true), want.db, 2e-5, 2e-5)
			}
			loss.ReleaseGraph()
		})
	}
}

func TestConvTranspose2dGradCheck(t *testing.T) {
	cases := []struct {
		name    string
		xShape  []int
		wShape  []int
		bias    bool
		options ConvTranspose2dOptions
	}{
		{"basic", []int{1, 2, 2, 3}, []int{2, 2, 2, 2}, true, ConvTranspose2dOptions{}},
		{"groups-stride", []int{1, 4, 2, 2}, []int{4, 2, 2, 2}, true, ConvTranspose2dOptions{Stride: [2]int{2, 2}, Padding: [2]int{1, 0}, OutputPadding: [2]int{1, 1}, Groups: 2}},
		{"dilation", []int{1, 2, 2, 3}, []int{2, 1, 2, 2}, false, ConvTranspose2dOptions{Padding: [2]int{1, 0}, Dilation: [2]int{2, 1}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := Must(convTranspose2dValues(numel(tc.xShape), .19), tc.xShape, true)
			defer x.Close()
			w := Must(convTranspose2dValues(numel(tc.wShape), .29), tc.wShape, true)
			defer w.Close()
			inputs := []*Tensor{x, w}
			var b *Tensor
			if tc.bias {
				groups := tc.options.Groups
				if groups == 0 {
					groups = 1
				}
				b = Must(convTranspose2dValues(tc.wShape[1]*groups, .13), []int{tc.wShape[1] * groups}, true)
				defer b.Close()
				inputs = append(inputs, b)
			}
			err := GradCheck(func(in ...*Tensor) *Tensor {
				if len(in) == 3 {
					return SumAll(ConvTranspose2d(in[0], in[1], in[2], tc.options))
				}
				return SumAll(ConvTranspose2d(in[0], in[1], nil, tc.options))
			}, inputs, 1e-3, 1e-2, 1e-2)
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestConvTranspose2dLayer(t *testing.T) {
	opts := ConvTranspose2dOptions{Groups: 2, Stride: [2]int{2, 2}, Padding: [2]int{1, 0}, OutputPadding: [2]int{1, 0}}
	for _, biased := range []bool{false, true} {
		l, err := NewConvTranspose2dLayer(4, 6, [2]int{2, 3}, opts, biased, tensor.CPU)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(l.Weight.Shape, []int{4, 3, 2, 3}) {
			t.Fatalf("weight shape %v", l.Weight.Shape)
		}
		if (l.Bias != nil) != biased {
			t.Fatal("bias choice not preserved")
		}
		if biased && !slices.Equal(l.Bias.Shape, []int{6}) {
			t.Fatalf("bias shape %v", l.Bias.Shape)
		}
		root := Module{Children: []NamedModule{{"deconv", l.StateModule()}}}
		root.Train(true)
		if !l.Module.Training {
			t.Fatal("training mode not propagated")
		}
		state := root.StateDict()
		if len(state) != 1+btoi(biased) || state["deconv.weight"] == nil {
			t.Fatalf("state %v", state)
		}
		x := conv2dTestTensor(t, convTranspose2dValues(1*4*2*2, .21), []int{1, 4, 2, 2}, tensor.CPU, true)
		y := l.Forward(x)
		want := ConvTranspose2d(x, l.Weight, l.Bias, opts)
		conv2dClose(t, "layer output", conv2dHost(t, y, false), conv2dHost(t, want, false), 0, 0)
		loss := SumAll(y)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		if l.Weight.Grad == nil {
			t.Fatal("layer weight gradient missing")
		}
		loss.ReleaseGraph()
		want.ReleaseGraph()
		l.Weight.Close()
		if l.Bias != nil {
			l.Bias.Close()
		}
	}
	for _, bad := range []func() error{
		func() error {
			_, err := NewConvTranspose2dLayer(0, 2, [2]int{2, 2}, ConvTranspose2dOptions{}, true, tensor.CPU)
			return err
		},
		func() error {
			_, err := NewConvTranspose2dLayer(4, 6, [2]int{2, 2}, ConvTranspose2dOptions{Groups: 4}, true, tensor.CPU)
			return err
		},
		func() error {
			_, err := NewConvTranspose2dLayer(2, 2, [2]int{0, 2}, ConvTranspose2dOptions{}, true, tensor.CPU)
			return err
		},
		func() error {
			_, err := NewConvTranspose2dLayer(2, 2, [2]int{2, 2}, ConvTranspose2dOptions{Stride: [2]int{2, 2}, OutputPadding: [2]int{2, 0}}, true, tensor.CPU)
			return err
		},
	} {
		if err := bad(); err == nil {
			t.Fatal("invalid ConvTranspose2dLayer accepted")
		}
	}
}

func TestConvTranspose2dValidation(t *testing.T) {
	x := conv2dTestTensor(t, make([]float32, 2*2*3*3), []int{2, 2, 3, 3}, tensor.CPU, false)
	w := conv2dTestTensor(t, make([]float32, 2*2*2*2), []int{2, 2, 2, 2}, tensor.CPU, false)
	badBias := conv2dTestTensor(t, make([]float32, 2), []int{2, 1}, tensor.CPU, false)
	for name, fn := range map[string]func(){
		"output-padding": func() {
			ConvTranspose2d(x, w, nil, ConvTranspose2dOptions{Stride: [2]int{2, 2}, OutputPadding: [2]int{2, 0}})
		},
		"negative-padding": func() {
			ConvTranspose2d(x, w, nil, ConvTranspose2dOptions{Padding: [2]int{-1, 0}})
		},
		"negative-dilation": func() {
			ConvTranspose2d(x, w, nil, ConvTranspose2dOptions{Dilation: [2]int{-1, 1}})
		},
		"groups": func() {
			ConvTranspose2d(x, w, nil, ConvTranspose2dOptions{Groups: 3})
		},
		"channel": func() {
			badW := conv2dTestTensor(t, make([]float32, 3*2*2*2), []int{3, 2, 2, 2}, tensor.CPU, false)
			ConvTranspose2d(x, badW, nil, ConvTranspose2dOptions{})
		},
		"bias": func() { ConvTranspose2d(x, w, badBias, ConvTranspose2dOptions{}) },
		"rank": func() {
			rank3 := conv2dTestTensor(t, make([]float32, 8), []int{2, 2, 2}, tensor.CPU, false)
			ConvTranspose2d(rank3, w, nil, ConvTranspose2dOptions{})
		},
	} {
		t.Run(name, func(t *testing.T) {
			panicked := false
			func() { defer func() { panicked = recover() != nil }(); fn() }()
			if !panicked {
				t.Fatal("invalid ConvTranspose2d input accepted")
			}
		})
	}
	a := ConvTranspose2d(x, w, nil, ConvTranspose2dOptions{})
	b := ConvTranspose2d(x, w, nil, ConvTranspose2dOptions{Stride: [2]int{1, 1}, Dilation: [2]int{1, 1}, Groups: 1})
	conv2dClose(t, "zero defaults", conv2dHost(t, a, false), conv2dHost(t, b, false), 0, 0)
	a.ReleaseGraph()
	b.ReleaseGraph()
}

func BenchmarkConvTranspose2dCPU(b *testing.B) {
	cases := []struct {
		name    string
		xShape  []int
		wShape  []int
		options ConvTranspose2dOptions
	}{
		{
			"b4_c32to32_k4_s2_hw16",
			[]int{4, 32, 16, 16},
			[]int{32, 32, 4, 4},
			ConvTranspose2dOptions{Stride: [2]int{2, 2}, Padding: [2]int{1, 1}},
		},
		{
			"b4_c64to32_k3_s1_hw14",
			[]int{4, 64, 14, 14},
			[]int{64, 32, 3, 3},
			ConvTranspose2dOptions{Padding: [2]int{1, 1}},
		},
	}
	for _, tc := range cases {
		spec, err := convTranspose2dShape(tc.xShape, tc.wShape, tc.options)
		if err != nil {
			b.Fatal(err)
		}
		x := Must(make([]float32, numel(tc.xShape)), tc.xShape, true)
		w := Must(make([]float32, numel(tc.wShape)), tc.wShape, true)
		bias := Must(make([]float32, spec.outC), []int{spec.outC}, true)
		up := Must(make([]float32, numel(spec.outputShape())), spec.outputShape(), false)
		b.Run(tc.name+"/forward", func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				y := ConvTranspose2d(x, w, bias, tc.options)
				y.ReleaseGraph()
			}
		})
		b.Run(tc.name+"/forward+backward", func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				x.ZeroGrad()
				w.ZeroGrad()
				bias.ZeroGrad()
				y := ConvTranspose2d(x, w, bias, tc.options)
				if err := y.BackwardWithGrad(up); err != nil {
					b.Fatal(err)
				}
				y.ReleaseGraph()
			}
		})
	}
}
