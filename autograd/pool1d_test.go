package autograd

import (
	"math"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func pool1dRefValues(n int, seed float64) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(math.Sin(float64(i+1)*seed)) * .7
	}
	return v
}

func pool1dRefMax(x []float32, shape []int, kernel, stride, padding int, up []float32) (y, dx []float32, outLen int) {
	n, c, length := shape[0], shape[1], shape[2]
	if stride == 0 {
		stride = kernel
	}
	outLen = (length+2*padding-kernel)/stride + 1
	y = make([]float32, n*c*outLen)
	dx = make([]float32, len(x))
	for plane := 0; plane < n*c; plane++ {
		for o := 0; o < outLen; o++ {
			value := float32(math.Inf(-1))
			index := -1
			start := o*stride - padding
			for k := 0; k < kernel; k++ {
				src := start + k
				if src < 0 || src >= length {
					continue
				}
				p := plane*length + src
				v := x[p]
				if index < 0 || v > value {
					value, index = v, p
				}
			}
			pos := plane*outLen + o
			y[pos] = value
			if up != nil && index >= 0 {
				dx[index] += up[pos]
			}
		}
	}
	return
}

func pool1dRefAvg(x []float32, shape []int, kernel, stride, padding int, up []float32) (y, dx []float32, outLen int) {
	n, c, length := shape[0], shape[1], shape[2]
	if stride == 0 {
		stride = kernel
	}
	outLen = (length+2*padding-kernel)/stride + 1
	y = make([]float32, n*c*outLen)
	dx = make([]float32, len(x))
	for plane := 0; plane < n*c; plane++ {
		for o := 0; o < outLen; o++ {
			start := o*stride - padding
			var sum float32
			for k := 0; k < kernel; k++ {
				src := start + k
				if src >= 0 && src < length {
					sum += x[plane*length+src]
				}
			}
			pos := plane*outLen + o
			y[pos] = sum / float32(kernel)
			if up != nil {
				share := up[pos] / float32(kernel)
				for k := 0; k < kernel; k++ {
					src := start + k
					if src >= 0 && src < length {
						dx[plane*length+src] += share
					}
				}
			}
		}
	}
	return
}

func pool1dRefAdaptiveAvg(x []float32, shape []int, outLen int, up []float32) (y, dx []float32) {
	n, c, length := shape[0], shape[1], shape[2]
	y = make([]float32, n*c*outLen)
	dx = make([]float32, len(x))
	for plane := 0; plane < n*c; plane++ {
		for o := 0; o < outLen; o++ {
			start := o * length / outLen
			end := ((o+1)*length + outLen - 1) / outLen
			var sum float32
			for src := start; src < end; src++ {
				sum += x[plane*length+src]
			}
			pos := plane*outLen + o
			y[pos] = sum / float32(end-start)
			if up != nil {
				share := up[pos] / float32(end-start)
				for src := start; src < end; src++ {
					dx[plane*length+src] += share
				}
			}
		}
	}
	return
}

func TestPool1dParity(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		shape := []int{2, 3, 7}
		values := pool1dRefValues(numel(shape), .41)
		cases := []struct {
			name                    string
			kind                    string
			kernel, stride, padding int
			outLen                  int
		}{
			{"max", "max", 3, 2, 1, 0},
			{"max-default-stride", "max", 2, 0, 0, 0},
			{"avg", "avg", 3, 2, 1, 0},
			{"avg-default-stride", "avg", 4, 0, 0, 0},
			{"adaptive-avg-down", "adaptive", 0, 0, 0, 3},
			{"adaptive-avg-up", "adaptive", 0, 0, 0, 9},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				var outLen int
				if tc.kind == "adaptive" {
					outLen = tc.outLen
				} else {
					stride := tc.stride
					if stride == 0 {
						stride = tc.kernel
					}
					outLen = (shape[2]+2*tc.padding-tc.kernel)/stride + 1
				}
				outShape := []int{shape[0], shape[1], outLen}
				up := pool1dRefValues(numel(outShape), .29)
				var wantY, wantDX []float32
				switch tc.kind {
				case "max":
					wantY, wantDX, _ = pool1dRefMax(values, shape, tc.kernel, tc.stride, tc.padding, up)
				case "avg":
					wantY, wantDX, _ = pool1dRefAvg(values, shape, tc.kernel, tc.stride, tc.padding, up)
				default:
					wantY, wantDX = pool1dRefAdaptiveAvg(values, shape, outLen, up)
				}
				x := conv2dTestTensor(t, values, shape, device, true)
				var y *Tensor
				switch tc.kind {
				case "max":
					y = MaxPool1d(x, tc.kernel, tc.stride, tc.padding)
				case "avg":
					y = AvgPool1d(x, tc.kernel, tc.stride, tc.padding)
				default:
					y = AdaptiveAvgPool1d(x, outLen)
				}
				if !slices.Equal(y.Shape, outShape) {
					t.Fatalf("shape %v want %v", y.Shape, outShape)
				}
				conv2dClose(t, "pool1d output", conv2dHost(t, y, false), wantY, 2e-5, 2e-5)
				upstream := conv2dTestTensor(t, up, outShape, device, false)
				loss := weightedSum(y, upstream)
				if err := loss.Backward(); err != nil {
					t.Fatal(err)
				}
				conv2dClose(t, "pool1d gradient", conv2dHost(t, x, true), wantDX, 2e-5, 2e-5)
				loss.ReleaseGraph()
			})
		}
	})
}

func TestPool1dGradCheck(t *testing.T) {
	values := []float32{.2, -.4, .7, .1, .6, -.3, .4, .9, -.5, .3, -.1, .8}
	cases := []struct {
		name string
		run  func(*Tensor) *Tensor
	}{
		{"max", func(x *Tensor) *Tensor { return MaxPool1d(x, 2, 2, 0) }},
		{"max-padded", func(x *Tensor) *Tensor { return MaxPool1d(x, 3, 1, 1) }},
		{"avg", func(x *Tensor) *Tensor { return AvgPool1d(x, 2, 2, 0) }},
		{"avg-padded", func(x *Tensor) *Tensor { return AvgPool1d(x, 3, 2, 1) }},
		{"adaptive-avg", func(x *Tensor) *Tensor { return AdaptiveAvgPool1d(x, 5) }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := Must(values, []int{1, 2, 6}, true)
			defer x.Close()
			if err := GradCheck(func(in ...*Tensor) *Tensor {
				return SumAll(tc.run(in[0]))
			}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestPool1dValidation(t *testing.T) {
	x := conv2dTestTensor(t, make([]float32, 1*2*6), []int{1, 2, 6}, tensor.CPU, false)
	rank2 := conv2dTestTensor(t, make([]float32, 6), []int{2, 3}, tensor.CPU, false)
	for name, fn := range map[string]func(){
		"max-rank":      func() { MaxPool1d(rank2, 2, 1, 0) },
		"max-kernel":    func() { MaxPool1d(x, 0, 1, 0) },
		"max-padding":   func() { MaxPool1d(x, 2, 1, 2) },
		"avg-rank":      func() { AvgPool1d(rank2, 2, 1, 0) },
		"avg-stride":    func() { AvgPool1d(x, 2, -1, 0) },
		"adaptive-rank": func() { AdaptiveAvgPool1d(rank2, 2) },
		"adaptive-zero": func() { AdaptiveAvgPool1d(x, 0) },
	} {
		t.Run(name, func(t *testing.T) {
			panicked := false
			func() { defer func() { panicked = recover() != nil }(); fn() }()
			if !panicked {
				t.Fatal("invalid Pool1d input accepted")
			}
		})
	}
}

func adaptiveMax2dRef(x []float32, shape []int, outH, outW int, up []float32) (y, dx []float32) {
	batch, channels, h, w := shape[0], shape[1], shape[2], shape[3]
	planes := batch * channels
	y = make([]float32, planes*outH*outW)
	dx = make([]float32, len(x))
	for plane := 0; plane < planes; plane++ {
		for oy := 0; oy < outH; oy++ {
			y0, y1 := adaptiveBin(oy, h, outH)
			for ox := 0; ox < outW; ox++ {
				x0, x1 := adaptiveBin(ox, w, outW)
				value := float32(math.Inf(-1))
				index := -1
				for yy := y0; yy < y1; yy++ {
					for xx := x0; xx < x1; xx++ {
						p := plane*h*w + yy*w + xx
						v := x[p]
						if index < 0 || v > value {
							value, index = v, p
						}
					}
				}
				pos := (plane*outH+oy)*outW + ox
				y[pos] = value
				if up != nil && index >= 0 {
					dx[index] += up[pos]
				}
			}
		}
	}
	return
}

func TestAdaptiveMaxPool2dParity(t *testing.T) {
	cases := []struct {
		name       string
		shape      []int
		outH, outW int
	}{
		{"down", []int{2, 2, 3, 4}, 2, 3},
		{"overlap", []int{1, 2, 5, 4}, 3, 5},
		{"tie", []int{1, 1, 2, 2}, 1, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var values []float32
			if tc.name == "tie" {
				values = []float32{1, 2, 2, 1}
			} else {
				values = pool1dRefValues(numel(tc.shape), .37)
			}
			outShape := []int{tc.shape[0], tc.shape[1], tc.outH, tc.outW}
			up := pool1dRefValues(numel(outShape), .53)
			wantY, wantDX := adaptiveMax2dRef(values, tc.shape, tc.outH, tc.outW, up)
			x := conv2dTestTensor(t, values, tc.shape, tensor.CPU, true)
			y := AdaptiveMaxPool2d(x, tc.outH, tc.outW)
			if !slices.Equal(y.Shape, outShape) {
				t.Fatalf("shape %v want %v", y.Shape, outShape)
			}
			conv2dClose(t, "adaptive max output", conv2dHost(t, y, false), wantY, 0, 0)
			upstream := conv2dTestTensor(t, up, outShape, tensor.CPU, false)
			loss := weightedSum(y, upstream)
			if err := loss.Backward(); err != nil {
				t.Fatal(err)
			}
			conv2dClose(t, "adaptive max gradient", conv2dHost(t, x, true), wantDX, 0, 0)
			loss.ReleaseGraph()
		})
	}
	x := Must(pool1dRefValues(1*2*3*4, .31), []int{1, 2, 3, 4}, true)
	defer x.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return SumAll(AdaptiveMaxPool2d(in[0], 2, 3))
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatal(err)
	}
}

func TestAdaptiveMaxPool2dValidation(t *testing.T) {
	x := conv2dTestTensor(t, make([]float32, 1*2*3*4), []int{1, 2, 3, 4}, tensor.CPU, false)
	rank3 := conv2dTestTensor(t, make([]float32, 2*3*4), []int{2, 3, 4}, tensor.CPU, false)
	for name, fn := range map[string]func(){
		"rank":        func() { AdaptiveMaxPool2d(rank3, 1, 1) },
		"zero-height": func() { AdaptiveMaxPool2d(x, 0, 2) },
		"zero-width":  func() { AdaptiveMaxPool2d(x, 2, 0) },
		"oversized":   func() { AdaptiveMaxPool2d(x, 1<<30, 2) },
	} {
		t.Run(name, func(t *testing.T) {
			panicked := false
			func() { defer func() { panicked = recover() != nil }(); fn() }()
			if !panicked {
				t.Fatal("invalid AdaptiveMaxPool2d input accepted")
			}
		})
	}
}

func pixelShuffleRef(x []float32, shape []int, r int, up []float32) (y, dx []float32) {
	n, channels, h, w := shape[0], shape[1], shape[2], shape[3]
	c := channels / (r * r)
	outShape := []int{n, c, h * r, w * r}
	y = make([]float32, numel(outShape))
	dx = make([]float32, len(x))
	for nn := 0; nn < n; nn++ {
		for cc := 0; cc < c; cc++ {
			for hh := 0; hh < h; hh++ {
				for ww := 0; ww < w; ww++ {
					for i := 0; i < r; i++ {
						for j := 0; j < r; j++ {
							inIdx := ((nn*channels+cc*r*r+i*r+j)*h+hh)*w + ww
							outIdx := ((nn*c+cc)*(h*r)+hh*r+i)*(w*r) + ww*r + j
							y[outIdx] = x[inIdx]
							if up != nil {
								dx[inIdx] = up[outIdx]
							}
						}
					}
				}
			}
		}
	}
	return
}

func TestPixelShuffleParity(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		cases := []struct {
			name  string
			shape []int
			r     int
		}{
			{"r2", []int{2, 8, 3, 4}, 2},
			{"r1", []int{1, 3, 2, 2}, 1},
			{"r3", []int{1, 9, 2, 2}, 3},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				values := pool1dRefValues(numel(tc.shape), .43)
				outShape := []int{tc.shape[0], tc.shape[1] / (tc.r * tc.r), tc.shape[2] * tc.r, tc.shape[3] * tc.r}
				up := pool1dRefValues(numel(outShape), .61)
				wantY, wantDX := pixelShuffleRef(values, tc.shape, tc.r, up)
				x := conv2dTestTensor(t, values, tc.shape, device, true)
				y := PixelShuffle(x, tc.r)
				if !slices.Equal(y.Shape, outShape) {
					t.Fatalf("shape %v want %v", y.Shape, outShape)
				}
				conv2dClose(t, "pixel shuffle output", conv2dHost(t, y, false), wantY, 0, 0)
				upstream := conv2dTestTensor(t, up, outShape, device, false)
				loss := weightedSum(y, upstream)
				if err := loss.Backward(); err != nil {
					t.Fatal(err)
				}
				conv2dClose(t, "pixel shuffle gradient", conv2dHost(t, x, true), wantDX, 0, 0)
				loss.ReleaseGraph()
			})
		}
	})
}

func TestPixelShuffleValidation(t *testing.T) {
	x := conv2dTestTensor(t, make([]float32, 1*8*2*2), []int{1, 8, 2, 2}, tensor.CPU, false)
	badChannels := conv2dTestTensor(t, make([]float32, 1*3*2*2), []int{1, 3, 2, 2}, tensor.CPU, false)
	rank3 := conv2dTestTensor(t, make([]float32, 8*2*2), []int{8, 2, 2}, tensor.CPU, false)
	for name, fn := range map[string]func(){
		"zero-factor":     func() { PixelShuffle(x, 0) },
		"negative-factor": func() { PixelShuffle(x, -2) },
		"channels":        func() { PixelShuffle(badChannels, 2) },
		"rank":            func() { PixelShuffle(rank3, 2) },
	} {
		t.Run(name, func(t *testing.T) {
			panicked := false
			func() { defer func() { panicked = recover() != nil }(); fn() }()
			if !panicked {
				t.Fatal("invalid PixelShuffle input accepted")
			}
		})
	}
	x2 := Must(make([]float32, 1*4*2*2), []int{1, 4, 2, 2}, true)
	defer x2.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return SumAll(PixelShuffle(in[0], 2))
	}, []*Tensor{x2}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatal(err)
	}
}

func TestClipGradValue(t *testing.T) {
	n := 50003
	values := make([]float32, n)
	grads := make([]float32, n)
	want := make([]float32, n)
	for i := range values {
		values[i] = float32(i%7) * .1
		grads[i] = float32(math.Sin(float64(i)*.73)) * 5
		want[i] = grads[i]
		if want[i] > 1.25 {
			want[i] = 1.25
		} else if want[i] < -1.25 {
			want[i] = -1.25
		}
	}
	noGrad := Must(values, []int{n}, true)
	defer noGrad.Close()
	x := Must(values, []int{n}, true)
	defer x.Close()
	x.Grad = append([]float32(nil), grads...)
	y := Must([]float32{1, -1}, []int{2}, true)
	defer y.Close()
	y.Grad = []float32{3, -4}
	params := []Parameter{
		{Name: "x", Value: x},
		{Name: "y", Value: y},
		{Name: "no-grad", Value: noGrad},
		{Name: "nil", Value: nil},
	}
	ClipGradValue(params, 1.25)
	conv2dClose(t, "clipped x", x.Grad, want, 0, 0)
	conv2dClose(t, "clipped y", y.Grad, []float32{1.25, -1.25}, 0, 0)
	if noGrad.Grad != nil {
		t.Fatal("ClipGradValue initialized a missing gradient")
	}
	ClipGradValue(params, 0)
	conv2dClose(t, "zero clip x", x.Grad, make([]float32, n), 0, 0)
	conv2dClose(t, "zero clip y", y.Grad, []float32{0, 0}, 0, 0)
	ClipGradValue(nil, 1)
	panicked := false
	func() { defer func() { panicked = recover() != nil }(); ClipGradValue(params, -1) }()
	if !panicked {
		t.Fatal("negative clip value accepted")
	}
	inference := Must([]float32{1}, []int{1}, true)
	inference.Device = tensor.Vulkan
	defer func() {
		inference.Device = tensor.CPU
		inference.Close()
	}()
	panicked = false
	func() {
		defer func() { panicked = recover() != nil }()
		ClipGradValue([]Parameter{{"inf", inference}}, 1)
	}()
	if !panicked {
		t.Fatal("inference tensor accepted by ClipGradValue")
	}
}
