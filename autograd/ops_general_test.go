package autograd

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func generalMust(t *testing.T, vals []float32, shape []int) *Tensor {
	t.Helper()
	x, err := New(append([]float32(nil), vals...), shape, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(x.Close)
	return x
}

func generalGradCheck(t *testing.T, name string, fn func(...*Tensor) *Tensor, inputs ...*Tensor) {
	t.Helper()
	if err := GradCheck(fn, inputs, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("%s GradCheck: %v", name, err)
	}
}

func generalPanics(t *testing.T, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	fn()
}

func TestGeneralShapeAndReshape(t *testing.T) {
	x := generalMust(t, []float32{1, 2, 3, 4, 5, 6}, []int{2, 3})
	r := Reshape(x, -1, 2)
	if !slices.Equal(r.Shape, []int{3, 2}) {
		t.Fatalf("Reshape(-1,2) shape=%v", r.Shape)
	}
	r.ReleaseGraph()
	generalPanics(t, func() { Reshape(x, -1, -1) })
	generalPanics(t, func() { Reshape(x, -2, 3) })
	generalPanics(t, func() { Reshape(x, -1, 4) })
	empty, err := Zeros([]int{0, 3}, tensor.CPU, false)
	if err != nil {
		t.Fatal(err)
	}
	defer empty.Close()
	generalPanics(t, func() { Reshape(empty, -1, 0) })
	if got := Reshape(empty, -1, 2).Shape; !slices.Equal(got, []int{0, 2}) {
		t.Fatalf("zero Reshape(-1,2) shape=%v", got)
	}

	u := Unsqueeze(x, -1)
	if !slices.Equal(u.Shape, []int{2, 3, 1}) {
		t.Fatalf("Unsqueeze(-1) shape=%v", u.Shape)
	}
	u.ReleaseGraph()
	u2 := Unsqueeze(x, -3)
	if !slices.Equal(u2.Shape, []int{1, 2, 3}) {
		t.Fatalf("Unsqueeze(-3) shape=%v", u2.Shape)
	}
	u2.ReleaseGraph()
	generalPanics(t, func() { Unsqueeze(x, -4) })
	generalPanics(t, func() { Unsqueeze(x, 3) })

	p := Permute(x, -1, 0)
	if !slices.Equal(p.Shape, []int{3, 2}) {
		t.Fatalf("Permute(-1,0) shape=%v", p.Shape)
	}
	conv2dClose(t, "Permute(-1,0)", conv2dHost(t, p, false), []float32{1, 4, 2, 5, 3, 6}, 0, 0)
	p.ReleaseGraph()
	generalPanics(t, func() { Permute(x, 0, -2) })
	generalPanics(t, func() { Permute(x, 0, 0) })
	generalPanics(t, func() { Permute(x, -1) })
}

func TestGeneralLinear(t *testing.T) {
	xVals := []float32{1, 2, 3, 4, 5, 6}
	wVals := []float32{1, 0, -1, 0, 1, 0, -1, 0, 1, 2, 2, 2}
	bVals := []float32{0.5, -0.5, 1, -1}
	x := generalMust(t, xVals, []int{2, 3})
	w := generalMust(t, wVals, []int{4, 3})
	b := generalMust(t, bVals, []int{4})
	y := Linear(x, w, b)
	want := make([]float32, 2*4)
	for row := 0; row < 2; row++ {
		for col := 0; col < 4; col++ {
			var sum float32 = bVals[col]
			for k := 0; k < 3; k++ {
				sum += xVals[row*3+k] * wVals[col*3+k]
			}
			want[row*4+col] = sum
		}
	}
	conv2dClose(t, "Linear", conv2dHost(t, y, false), want, 1e-5, 1e-5)
	y.ReleaseGraph()

	generalGradCheck(t, "Linear", func(in ...*Tensor) *Tensor {
		return SumAll(Linear(in[0], in[1], in[2]))
	}, x, w, b)

	x1 := generalMust(t, []float32{1, -2, 3}, []int{3})
	y1 := Linear(x1, w, nil)
	if !slices.Equal(y1.Shape, []int{4}) {
		t.Fatalf("Linear 1D shape=%v", y1.Shape)
	}
	want1 := make([]float32, 4)
	for col := 0; col < 4; col++ {
		for k := 0; k < 3; k++ {
			want1[col] += x1.Data[k] * wVals[col*3+k]
		}
	}
	conv2dClose(t, "Linear 1D", conv2dHost(t, y1, false), want1, 1e-5, 1e-5)
	y1.ReleaseGraph()
	generalGradCheck(t, "Linear1D", func(in ...*Tensor) *Tensor {
		return SumAll(Linear(in[0], in[1], nil))
	}, x1, w)
	generalPanics(t, func() { Linear(x, generalMust(t, []float32{1, 2}, []int{2}), b) })
	generalPanics(t, func() { Linear(x, w, generalMust(t, []float32{1, 2}, []int{2})) })
	generalPanics(t, func() { Linear(generalMust(t, []float32{1, 2}, []int{2}), w, nil) })
}

func TestGeneralRMSNorm(t *testing.T) {
	xVals := []float32{0.5, -1.0, 2.0, -0.25, 1.5, 0.75}
	wVals := []float32{1.2, 0.8, -0.5}
	x := generalMust(t, xVals, []int{2, 3})
	w := generalMust(t, wVals, []int{3})
	eps := float32(1e-5)
	delegated := RMSNorm(x, w, eps)
	last := RMSNormLast(x, w, eps)
	conv2dClose(t, "RMSNorm weight", conv2dHost(t, delegated, false), conv2dHost(t, last, false), 1e-5, 1e-5)
	delegated.ReleaseGraph()
	last.ReleaseGraph()
	generalGradCheck(t, "RMSNormWeight", func(in ...*Tensor) *Tensor {
		return SumAll(RMSNorm(in[0], in[1], eps))
	}, x, w)

	nilWeight := RMSNorm(x, nil, eps)
	want := make([]float32, len(xVals))
	for row := 0; row < 2; row++ {
		var sq float32
		for c := 0; c < 3; c++ {
			v := xVals[row*3+c]
			sq += v * v
		}
		inv := float32(1 / math.Sqrt(float64(sq/3+eps)))
		for c := 0; c < 3; c++ {
			want[row*3+c] = xVals[row*3+c] * inv
		}
	}
	conv2dClose(t, "RMSNorm nil weight", conv2dHost(t, nilWeight, false), want, 1e-5, 1e-5)
	nilWeight.ReleaseGraph()
	generalGradCheck(t, "RMSNormNilWeight", func(in ...*Tensor) *Tensor {
		return SumAll(RMSNorm(in[0], nil, eps))
	}, x)

	generalPanics(t, func() { RMSNorm(x, nil, 0) })
	generalPanics(t, func() { RMSNorm(x, nil, -1) })
	generalPanics(t, func() { RMSNorm(Must([]float32{1}, []int{}, false), nil, eps) })
}

func generalConv1dRef(x []float32, n, c, l int, w []float32, outC, groupIn, k int, bias []float32, groups, stride, padding, dilation int) ([]float32, []int) {
	span := dilation*(k-1) + 1
	outL := (l+2*padding-span)/stride + 1
	cg, og := c/groups, outC/groups
	y := make([]float32, n*outL*outC)
	for ni := 0; ni < n; ni++ {
		for oi := 0; oi < outL; oi++ {
			for oc := 0; oc < outC; oc++ {
				g := oc / og
				var sum float32
				if bias != nil {
					sum = bias[oc]
				}
				for ic := 0; ic < cg; ic++ {
					globalC := g*cg + ic
					for tap := 0; tap < k; tap++ {
						src := oi*stride - padding + tap*dilation
						if src < 0 || src >= l {
							continue
						}
						sum += x[(ni*l+src)*c+globalC] * w[(oc*groupIn+ic)*k+tap]
					}
				}
				y[(ni*outL+oi)*outC+oc] = sum
			}
		}
	}
	return y, []int{n, outL, outC}
}

func generalNLCToNCL(x []float32, n, l, c int) ([]float32, []int) {
	out := make([]float32, len(x))
	for ni := 0; ni < n; ni++ {
		for li := 0; li < l; li++ {
			for ci := 0; ci < c; ci++ {
				out[(ni*c+ci)*l+li] = x[(ni*l+li)*c+ci]
			}
		}
	}
	return out, []int{n, c, l}
}

func generalNLCToNCLValues(y []float32, n, outL, outC int) []float32 {
	out := make([]float32, len(y))
	for ni := 0; ni < n; ni++ {
		for li := 0; li < outL; li++ {
			for ci := 0; ci < outC; ci++ {
				out[(ni*outC+ci)*outL+li] = y[(ni*outL+li)*outC+ci]
			}
		}
	}
	return out
}

func TestGeneralConv1d(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	randVals := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.Float64()*2 - 1)
		}
		return out
	}
	n, c, l, outC, k := 1, 2, 5, 2, 3
	xVals := randVals(n * l * c)
	wVals := randVals(outC * c * k)
	bVals := randVals(outC)
	ref, refShape := generalConv1dRef(xVals, n, c, l, wVals, outC, c, k, bVals, 1, 1, 1, 1)

	// ChannelsLast [N,L,C] matches the time-major reference directly.
	xNLC := generalMust(t, xVals, []int{n, l, c})
	w := generalMust(t, wVals, []int{outC, c, k})
	b := generalMust(t, bVals, []int{outC})
	yNLC := Conv1dWithOptions(xNLC, w, b, Conv1dOptions{Padding: 1, ChannelsLast: true})
	if !slices.Equal(yNLC.Shape, refShape) {
		t.Fatalf("Conv1d NLC shape=%v want %v", yNLC.Shape, refShape)
	}
	conv2dClose(t, "Conv1d NLC", conv2dHost(t, yNLC, false), ref, 1e-5, 1e-5)
	yNLC.ReleaseGraph()
	generalGradCheck(t, "Conv1dNLC", func(in ...*Tensor) *Tensor {
		return SumAll(Conv1dWithOptions(in[0], in[1], in[2], Conv1dOptions{Padding: 1, ChannelsLast: true}))
	}, xNLC, w, b)

	// Default [N,C,L] layout transposes around the same convolution.
	xNCLVals, xNCLShape := generalNLCToNCL(xVals, n, l, c)
	xNCL := generalMust(t, xNCLVals, xNCLShape)
	yNCL := Conv1dWithOptions(xNCL, w, b, Conv1dOptions{Padding: 1})
	wantNCL := generalNLCToNCLValues(ref, n, refShape[1], outC)
	if !slices.Equal(yNCL.Shape, []int{n, outC, refShape[1]}) {
		t.Fatalf("Conv1d NCL shape=%v", yNCL.Shape)
	}
	conv2dClose(t, "Conv1d NCL", conv2dHost(t, yNCL, false), wantNCL, 1e-5, 1e-5)
	yNCL.ReleaseGraph()
	generalGradCheck(t, "Conv1dNCL", func(in ...*Tensor) *Tensor {
		return SumAll(Conv1dWithOptions(in[0], in[1], in[2], Conv1dOptions{Padding: 1}))
	}, xNCL, w, b)

	// Groups > 1 with per-group weight and bias slices.
	gn, gc, gl, gout, gk, groups := 1, 4, 5, 4, 3, 2
	gxVals := randVals(gn * gl * gc)
	gwVals := randVals(gout * (gc / groups) * gk)
	gbVals := randVals(gout)
	gref, grefShape := generalConv1dRef(gxVals, gn, gc, gl, gwVals, gout, gc/groups, gk, gbVals, groups, 1, 1, 1)
	gxNLC := generalMust(t, gxVals, []int{gn, gl, gc})
	gw := generalMust(t, gwVals, []int{gout, gc / groups, gk})
	gb := generalMust(t, gbVals, []int{gout})
	gy := Conv1dWithOptions(gxNLC, gw, gb, Conv1dOptions{Padding: 1, Groups: groups, ChannelsLast: true})
	conv2dClose(t, "Conv1d groups NLC", conv2dHost(t, gy, false), gref, 1e-5, 1e-5)
	gy.ReleaseGraph()
	generalGradCheck(t, "Conv1dGroupsNLC", func(in ...*Tensor) *Tensor {
		return SumAll(Conv1dWithOptions(in[0], in[1], in[2], Conv1dOptions{Padding: 1, Groups: groups, ChannelsLast: true}))
	}, gxNLC, gw, gb)

	gxNCLVals, gxNCLShape := generalNLCToNCL(gxVals, gn, gl, gc)
	gxNCL := generalMust(t, gxNCLVals, gxNCLShape)
	gyNCL := Conv1dWithOptions(gxNCL, gw, gb, Conv1dOptions{Padding: 1, Groups: groups})
	conv2dClose(t, "Conv1d groups NCL", conv2dHost(t, gyNCL, false), generalNLCToNCLValues(gref, gn, grefShape[1], gout), 1e-5, 1e-5)
	gyNCL.ReleaseGraph()
	generalGradCheck(t, "Conv1dGroupsNCL", func(in ...*Tensor) *Tensor {
		return SumAll(Conv1dWithOptions(in[0], in[1], in[2], Conv1dOptions{Padding: 1, Groups: groups}))
	}, gxNCL, gw, gb)

	// Zero options default stride, dilation and groups to one; nil bias is allowed.
	yNilBias := Conv1dWithOptions(xNLC, w, nil, Conv1dOptions{ChannelsLast: true})
	refNil, _ := generalConv1dRef(xVals, n, c, l, wVals, outC, c, k, nil, 1, 1, 0, 1)
	conv2dClose(t, "Conv1d nil bias defaults", conv2dHost(t, yNilBias, false), refNil, 1e-5, 1e-5)
	yNilBias.ReleaseGraph()

	badW := generalMust(t, randVals(outC*3*k), []int{outC, 3, k})
	generalPanics(t, func() {
		Conv1dWithOptions(xNLC, badW, nil, Conv1dOptions{Groups: 2, ChannelsLast: true})
	})
	generalPanics(t, func() {
		Conv1dWithOptions(xNLC, w, generalMust(t, []float32{1}, []int{1}), Conv1dOptions{ChannelsLast: true})
	})
}

func generalGroupNormRef(x []float32, shape []int, groups int, eps float32, w, b []float32, channelsLast bool) []float32 {
	n := shape[0]
	rank := len(shape)
	var c, spatial int
	var spatialDims []int
	if channelsLast {
		c = shape[rank-1]
		spatialDims = shape[1 : rank-1]
	} else {
		c = shape[1]
		spatialDims = shape[2:]
	}
	spatial = 1
	for _, d := range spatialDims {
		spatial *= d
	}
	xchw := x
	if channelsLast {
		xchw = make([]float32, len(x))
		for ni := 0; ni < n; ni++ {
			for s := 0; s < spatial; s++ {
				for ch := 0; ch < c; ch++ {
					xchw[(ni*c+ch)*spatial+s] = x[(ni*spatial+s)*c+ch]
				}
			}
		}
	}
	y := make([]float32, len(x))
	cg := c / groups
	for ni := 0; ni < n; ni++ {
		for g := 0; g < groups; g++ {
			var mean float32
			for ch := g * cg; ch < (g+1)*cg; ch++ {
				for s := 0; s < spatial; s++ {
					mean += xchw[(ni*c+ch)*spatial+s]
				}
			}
			count := float32(cg * spatial)
			mean /= count
			var variance float32
			for ch := g * cg; ch < (g+1)*cg; ch++ {
				for s := 0; s < spatial; s++ {
					d := xchw[(ni*c+ch)*spatial+s] - mean
					variance += d * d
				}
			}
			variance /= count
			inv := float32(1 / math.Sqrt(float64(variance+eps)))
			for ch := g * cg; ch < (g+1)*cg; ch++ {
				for s := 0; s < spatial; s++ {
					idx := (ni*c+ch)*spatial + s
					v := (xchw[idx] - mean) * inv
					if w != nil {
						v *= w[ch]
					}
					if b != nil {
						v += b[ch]
					}
					y[idx] = v
				}
			}
		}
	}
	if channelsLast {
		nlc := make([]float32, len(y))
		for ni := 0; ni < n; ni++ {
			for s := 0; s < spatial; s++ {
				for ch := 0; ch < c; ch++ {
					nlc[(ni*spatial+s)*c+ch] = y[(ni*c+ch)*spatial+s]
				}
			}
		}
		return nlc
	}
	return y
}

func TestGeneralGroupNorm(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	randVals := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.Float64()*2 - 1)
		}
		return out
	}
	xVals := randVals(2 * 4 * 3)
	wVals := randVals(4)
	bVals := randVals(4)
	x := generalMust(t, xVals, []int{2, 4, 3})
	w := generalMust(t, wVals, []int{4})
	b := generalMust(t, bVals, []int{4})

	y := GroupNormWithOptions(x, w, b, 2, GroupNormOptions{Eps: 1e-5})
	want := generalGroupNormRef(xVals, []int{2, 4, 3}, 2, 1e-5, wVals, bVals, false)
	conv2dClose(t, "GroupNorm rank3 NCL", conv2dHost(t, y, false), want, 1e-5, 1e-5)
	y.ReleaseGraph()
	generalGradCheck(t, "GroupNormRank3NCL", func(in ...*Tensor) *Tensor {
		return SumAll(GroupNormWithOptions(in[0], in[1], in[2], 2, GroupNormOptions{Eps: 1e-5}))
	}, x, w, b)

	// Default eps equals 1e-5.
	yDef := GroupNormWithOptions(x, nil, nil, 2, GroupNormOptions{})
	wantDef := generalGroupNormRef(xVals, []int{2, 4, 3}, 2, 1e-5, nil, nil, false)
	conv2dClose(t, "GroupNorm defaults nil affine", conv2dHost(t, yDef, false), wantDef, 1e-5, 1e-5)
	yDef.ReleaseGraph()

	// Rank 4 NCHW with optional bias only.
	x4Vals := randVals(1 * 4 * 2 * 2)
	x4 := generalMust(t, x4Vals, []int{1, 4, 2, 2})
	y4 := GroupNormWithOptions(x4, nil, b, 2, GroupNormOptions{})
	want4 := generalGroupNormRef(x4Vals, []int{1, 4, 2, 2}, 2, 1e-5, nil, bVals, false)
	conv2dClose(t, "GroupNorm rank4 NCHW bias only", conv2dHost(t, y4, false), want4, 1e-5, 1e-5)
	y4.ReleaseGraph()
	generalGradCheck(t, "GroupNormRank4NCHWBiasOnly", func(in ...*Tensor) *Tensor {
		return SumAll(GroupNormWithOptions(in[0], nil, in[1], 2, GroupNormOptions{}))
	}, x4, b)

	// Rank 4 channels-last layout with weight only.
	xCLVals := randVals(1 * 2 * 2 * 4)
	xCL := generalMust(t, xCLVals, []int{1, 2, 2, 4})
	yCL := GroupNormWithOptions(xCL, w, nil, 2, GroupNormOptions{ChannelsLast: true})
	wantCL := generalGroupNormRef(xCLVals, []int{1, 2, 2, 4}, 2, 1e-5, wVals, nil, true)
	conv2dClose(t, "GroupNorm rank4 channels last", conv2dHost(t, yCL, false), wantCL, 1e-5, 1e-5)
	yCL.ReleaseGraph()
	generalGradCheck(t, "GroupNormRank4ChannelsLast", func(in ...*Tensor) *Tensor {
		return SumAll(GroupNormWithOptions(in[0], in[1], nil, 2, GroupNormOptions{ChannelsLast: true}))
	}, xCL, w)

	// Rank 3 channels-last with full affine dispatches to the fast GroupNorm path.
	xCL3Vals := randVals(2 * 3 * 4)
	xCL3 := generalMust(t, xCL3Vals, []int{2, 3, 4})
	yCL3 := GroupNormWithOptions(xCL3, w, b, 2, GroupNormOptions{Eps: 1e-5, ChannelsLast: true})
	wantCL3 := generalGroupNormRef(xCL3Vals, []int{2, 3, 4}, 2, 1e-5, wVals, bVals, true)
	conv2dClose(t, "GroupNorm rank3 channels last", conv2dHost(t, yCL3, false), wantCL3, 1e-5, 1e-5)
	yCL3.ReleaseGraph()
	generalGradCheck(t, "GroupNormRank3ChannelsLast", func(in ...*Tensor) *Tensor {
		return SumAll(GroupNormWithOptions(in[0], in[1], in[2], 2, GroupNormOptions{Eps: 1e-5, ChannelsLast: true}))
	}, xCL3, w, b)

	// Rank 2 treats the last axis as channels.
	x2Vals := randVals(2 * 4)
	x2 := generalMust(t, x2Vals, []int{2, 4})
	y2 := GroupNormWithOptions(x2, w, nil, 2, GroupNormOptions{})
	want2 := generalGroupNormRef(x2Vals, []int{2, 4}, 2, 1e-5, wVals, nil, false)
	conv2dClose(t, "GroupNorm rank2", conv2dHost(t, y2, false), want2, 1e-5, 1e-5)
	y2.ReleaseGraph()

	generalPanics(t, func() { GroupNormWithOptions(x, w, b, 3, GroupNormOptions{}) })
	generalPanics(t, func() { GroupNormWithOptions(x, w, b, 2, GroupNormOptions{Eps: -1}) })
	generalPanics(t, func() {
		GroupNormWithOptions(generalMust(t, []float32{1, 2}, []int{2}), nil, nil, 1, GroupNormOptions{})
	})
}

func TestGeneralSumMeanKeepDimAndLogSumExp(t *testing.T) {
	vals := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24}
	x := generalMust(t, vals, []int{2, 3, 4})
	s := SumKeepDim(x, -1)
	if !slices.Equal(s.Shape, []int{2, 3, 1}) {
		t.Fatalf("SumKeepDim shape=%v", s.Shape)
	}
	wantSum := make([]float32, 6)
	for i := 0; i < 6; i++ {
		wantSum[i] = vals[i*4] + vals[i*4+1] + vals[i*4+2] + vals[i*4+3]
	}
	conv2dClose(t, "SumKeepDim", conv2dHost(t, s, false), wantSum, 1e-5, 1e-5)
	s.ReleaseGraph()
	generalGradCheck(t, "SumKeepDim", func(in ...*Tensor) *Tensor {
		return SumAll(Mul(SumKeepDim(in[0], -1), Scalar(in[0], 1)))
	}, x)

	m := MeanKeepDim(x, 0, 2)
	if !slices.Equal(m.Shape, []int{1, 3, 1}) {
		t.Fatalf("MeanKeepDim shape=%v", m.Shape)
	}
	m.ReleaseGraph()
	mAll := MeanKeepDim(x)
	if !slices.Equal(mAll.Shape, []int{1, 1, 1}) {
		t.Fatalf("MeanKeepDim all shape=%v", mAll.Shape)
	}
	conv2dClose(t, "MeanKeepDim all", conv2dHost(t, mAll, false), []float32{12.5}, 1e-5, 1e-5)
	mAll.ReleaseGraph()
	generalGradCheck(t, "MeanKeepDim", func(in ...*Tensor) *Tensor {
		return SumAll(MeanKeepDim(in[0], 1, -1))
	}, x)
	sAll := SumKeepDim(x)
	if !slices.Equal(sAll.Shape, []int{1, 1, 1}) {
		t.Fatalf("SumKeepDim all shape=%v", sAll.Shape)
	}
	conv2dClose(t, "SumKeepDim all", conv2dHost(t, sAll, false), []float32{300}, 1e-5, 1e-5)
	sAll.ReleaseGraph()
	generalPanics(t, func() { SumKeepDim(x, 0, -3) })
	generalPanics(t, func() { SumKeepDim(x, 0, 0) })

	// LogSumExp forward and backward across negative axis.
	ls := LogSumExp(x, -1, true)
	if !slices.Equal(ls.Shape, []int{2, 3, 1}) {
		t.Fatalf("LogSumExp keepDim shape=%v", ls.Shape)
	}
	wantLS := make([]float32, 6)
	for i := 0; i < 6; i++ {
		var maxV float64 = math.Inf(-1)
		for j := 0; j < 4; j++ {
			maxV = math.Max(maxV, float64(vals[i*4+j]))
		}
		var sum float64
		for j := 0; j < 4; j++ {
			sum += math.Exp(float64(vals[i*4+j]) - maxV)
		}
		wantLS[i] = float32(maxV + math.Log(sum))
	}
	conv2dClose(t, "LogSumExp", conv2dHost(t, ls, false), wantLS, 1e-5, 1e-5)
	ls.ReleaseGraph()
	generalGradCheck(t, "LogSumExp", func(in ...*Tensor) *Tensor {
		return SumAll(LogSumExp(in[0], 1, false))
	}, x)

	lsScalar := LogSumExp(generalMust(t, []float32{1, 2, 3}, []int{3}), 0, false)
	if !slices.Equal(lsScalar.Shape, []int{}) {
		t.Fatalf("LogSumExp scalar shape=%v", lsScalar.Shape)
	}
	lsScalar.ReleaseGraph()

	// Large offset remains finite and all -Inf returns -Inf without NaN.
	large := generalMust(t, []float32{1e8, 1e8, 1e8 - 8, 1e8 - 16}, []int{1, 2, 2})
	lsLarge := LogSumExp(large, -1, false)
	gotLarge := conv2dHost(t, lsLarge, false)
	for _, v := range gotLarge {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("LogSumExp large returned %v", v)
		}
	}
	lsLarge.ReleaseGraph()

	negInf := generalMust(t, []float32{float32(math.Inf(-1)), float32(math.Inf(-1))}, []int{1, 2})
	lsNegInf := LogSumExp(negInf, 1, false)
	gotNegInf := conv2dHost(t, lsNegInf, false)
	if len(gotNegInf) != 1 || !math.IsInf(float64(gotNegInf[0]), -1) {
		t.Fatalf("LogSumExp -Inf = %v, want -Inf", gotNegInf)
	}
	lsNegInf.ReleaseGraph()
}

func TestGeneralProd(t *testing.T) {
	xVals := []float32{1, 2, 3, 4, 5, 6}
	x := generalMust(t, xVals, []int{2, 3})
	p1 := Prod(x, 1)
	if !slices.Equal(p1.Shape, []int{2}) {
		t.Fatalf("Prod axis1 shape=%v", p1.Shape)
	}
	conv2dClose(t, "Prod axis1", conv2dHost(t, p1, false), []float32{6, 120}, 1e-5, 1e-5)
	p1.ReleaseGraph()
	generalGradCheck(t, "ProdAxis1", func(in ...*Tensor) *Tensor {
		return SumAll(Mul(Prod(in[0], 1), Scalar(in[0], 1)))
	}, x)

	pAll := Prod(x)
	if !slices.Equal(pAll.Shape, []int{}) {
		t.Fatalf("Prod all shape=%v", pAll.Shape)
	}
	conv2dClose(t, "Prod all", conv2dHost(t, pAll, false), []float32{720}, 1e-5, 1e-5)
	pAll.ReleaseGraph()
	generalGradCheck(t, "ProdAll", func(in ...*Tensor) *Tensor {
		return Prod(in[0])
	}, x)

	pMulti := Prod(x, 0, -1)
	if !slices.Equal(pMulti.Shape, []int{}) {
		t.Fatalf("Prod multi shape=%v", pMulti.Shape)
	}
	pMulti.ReleaseGraph()

	// Zero gradients: one zero passes the product of non-zeros; two zeros zero
	// every gradient in that slice.
	zVals := []float32{0, 2, 3, 0, 0, 4}
	z := generalMust(t, zVals, []int{2, 3})
	pz := Prod(z, 1)
	conv2dClose(t, "Prod zeros", conv2dHost(t, pz, false), []float32{0, 0}, 0, 0)
	loss := SumAll(pz)
	if err := loss.Backward(); err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "Prod zeros grad", conv2dHost(t, z, true), []float32{6, 0, 0, 0, 0, 0}, 1e-5, 1e-5)
	loss.ReleaseGraph()
	pz.ReleaseGraph()
	generalGradCheck(t, "ProdOneZero", func(in ...*Tensor) *Tensor {
		return SumAll(Prod(in[0], 1))
	}, generalMust(t, []float32{0, 2, 3, 4, 5, 6}, []int{2, 3}))

	// Direct compose path used for CUDA and inference devices.
	cz := generalMust(t, zVals, []int{2, 3})
	pc := prodComposed(cz, 1)
	conv2dClose(t, "prodComposed zeros", conv2dHost(t, pc, false), []float32{0, 0}, 0, 0)
	closs := SumAll(pc)
	if err := closs.Backward(); err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "prodComposed zeros grad", conv2dHost(t, cz, true), []float32{6, 0, 0, 0, 0, 0}, 1e-5, 1e-5)
	closs.ReleaseGraph()
	pc.ReleaseGraph()
}

func TestGeneralAxisOps(t *testing.T) {
	xVals := []float32{1, 5, 3, 2, 4, 6}
	x := generalMust(t, xVals, []int{2, 3})
	maxV, maxIdx := MaxAxis(x, 1, false)
	if !slices.Equal(maxV.Shape, []int{2}) || !slices.Equal(maxIdx, []int{1, 2}) {
		t.Fatalf("MaxAxis shape=%v idx=%v", maxV.Shape, maxIdx)
	}
	conv2dClose(t, "MaxAxis", conv2dHost(t, maxV, false), []float32{5, 6}, 0, 0)
	if err := SumAll(maxV).Backward(); err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "MaxAxis grad", conv2dHost(t, x, true), []float32{0, 1, 0, 0, 0, 1}, 1e-5, 1e-5)
	maxV.ReleaseGraph()

	y := generalMust(t, []float32{1, 5, 3, 2, 4, 6}, []int{2, 3})
	maxKeep, _ := MaxAxis(y, -1, true)
	if !slices.Equal(maxKeep.Shape, []int{2, 1}) {
		t.Fatalf("MaxAxis keepDim shape=%v", maxKeep.Shape)
	}
	maxKeep.ReleaseGraph()
	generalGradCheck(t, "MaxAxis", func(in ...*Tensor) *Tensor {
		v, _ := MaxAxis(in[0], 1, false)
		return SumAll(Mul(v, Scalar(in[0], 1)))
	}, generalMust(t, []float32{1, 5, 3, 2, 4, 6}, []int{2, 3}))

	minV, minIdx := MinAxis(x, -2, false)
	if !slices.Equal(minV.Shape, []int{3}) || !slices.Equal(minIdx, []int{0, 1, 0}) {
		t.Fatalf("MinAxis shape=%v idx=%v", minV.Shape, minIdx)
	}
	conv2dClose(t, "MinAxis", conv2dHost(t, minV, false), []float32{1, 4, 3}, 0, 0)
	minV.ReleaseGraph()
	generalGradCheck(t, "MinAxis", func(in ...*Tensor) *Tensor {
		v, _ := MinAxis(in[0], 0, false)
		return SumAll(v)
	}, generalMust(t, []float32{1, 5, 3, 2, 4, 6}, []int{2, 3}))

	r := Roll(generalMust(t, []float32{1, 2, 3, 4, 5}, []int{5}), 2, 0)
	conv2dClose(t, "Roll 2", conv2dHost(t, r, false), []float32{4, 5, 1, 2, 3}, 0, 0)
	r.ReleaseGraph()
	rNeg := Roll(generalMust(t, []float32{1, 2, 3, 4, 5}, []int{5}), -1, 0)
	conv2dClose(t, "Roll -1", conv2dHost(t, rNeg, false), []float32{2, 3, 4, 5, 1}, 0, 0)
	rNeg.ReleaseGraph()
	rBig := Roll(generalMust(t, []float32{1, 2, 3, 4, 5}, []int{5}), 12, -1)
	conv2dClose(t, "Roll shift mod dim", conv2dHost(t, rBig, false), []float32{4, 5, 1, 2, 3}, 0, 0)
	rBig.ReleaseGraph()
	generalGradCheck(t, "Roll", func(in ...*Tensor) *Tensor {
		return SumAll(Mul(Roll(in[0], -2, 1), Scalar(in[0], 1)))
	}, generalMust(t, []float32{1, 2, 3, 4, 5, 6}, []int{2, 3}))
}

func TestGeneralDiagOuterUnbindBroadcast(t *testing.T) {
	v := generalMust(t, []float32{1, 2, 3}, []int{3})
	d0 := Diag(v, 0)
	if !slices.Equal(d0.Shape, []int{3, 3}) {
		t.Fatalf("Diag 1D shape=%v", d0.Shape)
	}
	conv2dClose(t, "Diag 1D", conv2dHost(t, d0, false), []float32{1, 0, 0, 0, 2, 0, 0, 0, 3}, 0, 0)
	d0.ReleaseGraph()
	d1 := Diag(v, 1)
	if !slices.Equal(d1.Shape, []int{4, 4}) {
		t.Fatalf("Diag 1D k=1 shape=%v", d1.Shape)
	}
	conv2dClose(t, "Diag 1D k=1", conv2dHost(t, d1, false), []float32{
		0, 1, 0, 0,
		0, 0, 2, 0,
		0, 0, 0, 3,
		0, 0, 0, 0,
	}, 0, 0)
	d1.ReleaseGraph()
	dNeg := Diag(v, -1)
	conv2dClose(t, "Diag 1D k=-1", conv2dHost(t, dNeg, false), []float32{
		0, 0, 0, 0,
		1, 0, 0, 0,
		0, 2, 0, 0,
		0, 0, 3, 0,
	}, 0, 0)
	dNeg.ReleaseGraph()
	generalGradCheck(t, "Diag1D", func(in ...*Tensor) *Tensor {
		return SumAll(Mul(Diag(in[0], 1), Scalar(in[0], 1)))
	}, generalMust(t, []float32{1, 2, 3}, []int{3}))

	mVals := []float32{1, 2, 3, 4, 5, 6}
	m := generalMust(t, mVals, []int{2, 3})
	e0 := Diag(m, 0)
	if !slices.Equal(e0.Shape, []int{2}) {
		t.Fatalf("Diag 2D shape=%v", e0.Shape)
	}
	conv2dClose(t, "Diag 2D", conv2dHost(t, e0, false), []float32{1, 5}, 0, 0)
	e0.ReleaseGraph()
	e1 := Diag(m, 1)
	if !slices.Equal(e1.Shape, []int{2}) {
		t.Fatalf("Diag 2D k=1 shape=%v", e1.Shape)
	}
	conv2dClose(t, "Diag 2D k=1", conv2dHost(t, e1, false), []float32{2, 6}, 0, 0)
	e1.ReleaseGraph()
	eNeg := Diag(m, -1)
	conv2dClose(t, "Diag 2D k=-1", conv2dHost(t, eNeg, false), []float32{4}, 0, 0)
	eNeg.ReleaseGraph()
	eEmpty := Diag(m, 3)
	if !slices.Equal(eEmpty.Shape, []int{0}) {
		t.Fatalf("Diag 2D empty shape=%v", eEmpty.Shape)
	}
	eEmpty.ReleaseGraph()
	generalGradCheck(t, "Diag2D", func(in ...*Tensor) *Tensor {
		return SumAll(Mul(Diag(in[0], -1), Scalar(in[0], 1)))
	}, generalMust(t, mVals, []int{2, 3}))

	a := generalMust(t, []float32{1, 2}, []int{2})
	b := generalMust(t, []float32{3, 4, 5}, []int{3})
	o := Outer(a, b)
	if !slices.Equal(o.Shape, []int{2, 3}) {
		t.Fatalf("Outer shape=%v", o.Shape)
	}
	conv2dClose(t, "Outer", conv2dHost(t, o, false), []float32{3, 4, 5, 6, 8, 10}, 0, 0)
	o.ReleaseGraph()
	generalGradCheck(t, "Outer", func(in ...*Tensor) *Tensor {
		return SumAll(Mul(Outer(in[0], in[1]), Scalar(in[0], 1)))
	}, a, b)

	x := generalMust(t, []float32{1, 2, 3, 4, 5, 6}, []int{2, 3})
	parts := Unbind(x, -1)
	if len(parts) != 3 {
		t.Fatalf("Unbind len=%d", len(parts))
	}
	for i, want := range [][]float32{{1, 4}, {2, 5}, {3, 6}} {
		if !slices.Equal(parts[i].Shape, []int{2}) {
			t.Fatalf("Unbind part %d shape=%v", i, parts[i].Shape)
		}
		conv2dClose(t, "Unbind", conv2dHost(t, parts[i], false), want, 0, 0)
		parts[i].ReleaseGraph()
	}
	generalGradCheck(t, "Unbind", func(in ...*Tensor) *Tensor {
		ps := Unbind(in[0], 1)
		return SumAll(Add(Add(ps[0], MulScalar(ps[1], 2)), MulScalar(ps[2], 3)))
	}, x)

	exp := BroadcastTo(generalMust(t, []float32{1, 2, 3}, []int{1, 3}), 2, 3)
	conv2dClose(t, "BroadcastTo", conv2dHost(t, exp, false), []float32{1, 2, 3, 1, 2, 3}, 0, 0)
	exp.ReleaseGraph()
	generalGradCheck(t, "BroadcastTo", func(in ...*Tensor) *Tensor {
		return SumAll(Mul(BroadcastTo(in[0], 2, 3), Scalar(in[0], 1)))
	}, generalMust(t, []float32{1, 2, 3}, []int{1, 3}))
	generalPanics(t, func() { BroadcastTo(generalMust(t, []float32{1, 2}, []int{2}), 2, 3) })
}

func TestGeneralLayers(t *testing.T) {
	rng := rand.New(rand.NewSource(19))
	lin, err := NewLinearLayerWithOptions(3, 4, LinearOptions{Bias: false}, tensor.CPU, rng)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		lin.Weight.Close()
		if lin.Bias != nil {
			lin.Bias.Close()
		}
	})
	if lin.Bias != nil {
		t.Fatal("bias-free linear layer allocated bias")
	}
	if params := lin.StateModule().Parameters; len(params) != 1 || params[0].Name != "weight" {
		t.Fatalf("bias-free linear params=%+v", params)
	}
	x := generalMust(t, []float32{1, 2, 3}, []int{1, 3})
	y := lin.Forward(x)
	if !slices.Equal(y.Shape, []int{1, 4}) {
		t.Fatalf("bias-free linear shape=%v", y.Shape)
	}
	conv2dClose(t, "bias-free LinearLayer", conv2dHost(t, y, false), conv2dHost(t, Linear(x, lin.Weight, nil), false), 0, 0)
	y.ReleaseGraph()
	generalGradCheck(t, "BiasFreeLinearLayer", func(in ...*Tensor) *Tensor {
		return SumAll(lin.Forward(in[0]))
	}, generalMust(t, []float32{1, 2, 3}, []int{1, 3}))

	legacy, err := NewLinearLayer(3, 2, tensor.CPU, rng)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		legacy.Weight.Close()
		legacy.Bias.Close()
	}()
	if legacy.Bias == nil {
		t.Fatal("NewLinearLayer lost default bias")
	}
	ly := legacy.Forward(x)
	if !slices.Equal(ly.Shape, []int{1, 2}) {
		t.Fatalf("legacy linear shape=%v", ly.Shape)
	}
	ly.ReleaseGraph()

	opts := Conv1dOptions{Padding: 1, Groups: 2}
	cl, err := NewConv1dLayerWithOptions(4, 4, 3, opts, false, tensor.CPU, rng)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		cl.Weight.Close()
		if cl.Bias != nil {
			cl.Bias.Close()
		}
	})
	if cl.Bias != nil || !slices.Equal(cl.Weight.Shape, []int{4, 2, 3}) {
		t.Fatalf("conv layer weight/bias mismatch: shape=%v bias nil=%v", cl.Weight.Shape, cl.Bias == nil)
	}
	if params := cl.StateModule().Parameters; len(params) != 1 || params[0].Name != "weight" {
		t.Fatalf("bias-free conv params=%+v", params)
	}
	nclVals := make([]float32, 1*4*5)
	for i := range nclVals {
		nclVals[i] = float32(i%7-3) * 0.2
	}
	nlcVals := make([]float32, 1*5*4)
	for i := range nlcVals {
		nlcVals[i] = float32(i%5-2) * 0.15
	}
	xNCL := generalMust(t, nclVals, []int{1, 4, 5})
	outNCL := cl.Forward(xNCL)
	if !slices.Equal(outNCL.Shape, []int{1, 4, 5}) {
		t.Fatalf("conv layer NCL shape=%v", outNCL.Shape)
	}
	conv2dClose(t, "conv layer NCL", conv2dHost(t, outNCL, false),
		conv2dHost(t, Conv1dWithOptions(xNCL, cl.Weight, nil, *cl.Options), false), 0, 0)
	outNCL.ReleaseGraph()

	clCL, err := NewConv1dLayerWithOptions(4, 4, 3, Conv1dOptions{Padding: 1, Groups: 2, ChannelsLast: true}, true, tensor.CPU, rng)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		clCL.Weight.Close()
		clCL.Bias.Close()
	})
	if clCL.Bias == nil || len(clCL.StateModule().Parameters) != 2 {
		t.Fatalf("conv layer with bias params=%+v", clCL.StateModule().Parameters)
	}
	xNLC := generalMust(t, func() []float32 {
		out := make([]float32, 1*5*4)
		for i := range out {
			out[i] = float32(i%5-2) * 0.15
		}
		return out
	}(), []int{1, 5, 4})
	outNLC := clCL.Forward(xNLC)
	if !slices.Equal(outNLC.Shape, []int{1, 5, 4}) {
		t.Fatalf("conv layer CL shape=%v", outNLC.Shape)
	}
	outNLC.ReleaseGraph()
	if _, err := NewConv1dLayerWithOptions(4, 3, 3, Conv1dOptions{Groups: 2}, true, tensor.CPU, rng); err == nil {
		t.Fatal("expected conv layer group mismatch error")
	}
}
