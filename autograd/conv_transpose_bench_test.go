package autograd

import (
	"math"
	"testing"
)

type convTranspose1dRef struct {
	y, dx, dw, db []float32
}

func referenceConvTranspose1dCPU(x, w, b, up []float32, batch, inLen, inC, outC, kernel, stride, padding, outputPadding int) convTranspose1dRef {
	outLen := (inLen-1)*stride - 2*padding + kernel + outputPadding
	res := convTranspose1dRef{
		y:  make([]float32, batch*outLen*outC),
		dx: make([]float32, len(x)),
		dw: make([]float32, len(w)),
		db: make([]float32, outC),
	}
	for n := 0; n < batch; n++ {
		for ot := 0; ot < outLen; ot++ {
			base := (n*outLen + ot) * outC
			if b != nil {
				copy(res.y[base:base+outC], b)
			}
		}
	}
	for n := 0; n < batch; n++ {
		for it := 0; it < inLen; it++ {
			for ic := 0; ic < inC; ic++ {
				xIdx := (n*inLen+it)*inC + ic
				xv := x[xIdx]
				for oc := 0; oc < outC; oc++ {
					for k := 0; k < kernel; k++ {
						ot := it*stride - padding + k
						if ot < 0 || ot >= outLen {
							continue
						}
						wIdx := (ic*outC+oc)*kernel + k
						yIdx := (n*outLen+ot)*outC + oc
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
	if up != nil && b != nil {
		for n := 0; n < batch; n++ {
			for ot := 0; ot < outLen; ot++ {
				base := (n*outLen + ot) * outC
				for oc := 0; oc < outC; oc++ {
					res.db[oc] += up[base+oc]
				}
			}
		}
	}
	return res
}

func convTranspose1dValues(n int, seed float64) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(math.Sin(float64(i+1)*seed)) * .35
	}
	return v
}

func TestConvTranspose1dCPUReferenceMatrix(t *testing.T) {
	const inLen, inC, outC = 5, 2, 3
	for _, batch := range []int{1, 4} {
		for _, kernel := range []int{1, 3, 4, 5} {
			for _, stride := range []int{1, 2, 3} {
				for _, padding := range []int{0, 1, 2} {
					for _, outputPadding := range []int{0, 1} {
						if outputPadding >= stride {
							continue
						}
						outLen := (inLen-1)*stride - 2*padding + kernel + outputPadding
						if outLen <= 0 {
							continue
						}
						for _, withBias := range []bool{true, false} {
							t.Run("", func(t *testing.T) {
								xv := convTranspose1dValues(batch*inLen*inC, .41)
								wv := convTranspose1dValues(inC*outC*kernel, .29)
								var bv []float32
								if withBias {
									bv = convTranspose1dValues(outC, .17)
								}
								up := convTranspose1dValues(batch*outLen*outC, .23)
								want := referenceConvTranspose1dCPU(xv, wv, bv, up, batch, inLen, inC, outC, kernel, stride, padding, outputPadding)
								x := Must(xv, []int{batch, inLen, inC}, true)
								w := Must(wv, []int{inC, outC, kernel}, true)
								var b *Tensor
								if withBias {
									b = Must(bv, []int{outC}, true)
								}
								upT := Must(up, []int{batch, outLen, outC}, false)
								y := ConvTranspose1d(x, w, b, stride, padding, outputPadding)
								conv2dClose(t, "output", conv2dHost(t, y, false), want.y, 2e-5, 2e-5)
								loss := Sum(Mul(y, upT), 0, 1, 2)
								if err := loss.Backward(); err != nil {
									t.Fatal(err)
								}
								conv2dClose(t, "dx", conv2dHost(t, x, true), want.dx, 3e-5, 3e-5)
								conv2dClose(t, "dw", conv2dHost(t, w, true), want.dw, 3e-5, 3e-5)
								if b != nil {
									conv2dClose(t, "db", conv2dHost(t, b, true), want.db, 3e-5, 3e-5)
								}
								loss.ReleaseGraph()
								y.ReleaseGraph()
								x.Close()
								w.Close()
								if b != nil {
									b.Close()
								}
								upT.Close()
							})
						}
					}
				}
			}
		}
	}
}

func TestConvTranspose1dCPUGradCheck(t *testing.T) {
	cases := []struct {
		name                            string
		batch, inLen, inC, outC, kernel int
		stride, padding, outputPadding  int
		bias                            bool
	}{
		{"k3_s1_p0_bias", 1, 4, 2, 3, 3, 1, 0, 0, true},
		{"k4_s2_p1_op1_bias", 2, 4, 2, 2, 4, 2, 1, 1, true},
		{"k5_s3_p2_op1_nobias", 1, 4, 2, 2, 5, 3, 2, 1, false},
		{"k1_s1_p0_bias", 1, 4, 2, 2, 1, 1, 0, 0, true},
		{"k1_s2_p0_op1_bias", 1, 4, 2, 2, 1, 2, 0, 1, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			outLen := (tc.inLen-1)*tc.stride - 2*tc.padding + tc.kernel + tc.outputPadding
			x := Must(convTranspose1dValues(tc.batch*tc.inLen*tc.inC, .37), []int{tc.batch, tc.inLen, tc.inC}, true)
			w := Must(convTranspose1dValues(tc.inC*tc.outC*tc.kernel, .31), []int{tc.inC, tc.outC, tc.kernel}, true)
			var b *Tensor
			if tc.bias {
				b = Must(convTranspose1dValues(tc.outC, .19), []int{tc.outC}, true)
			}
			up := Must(convTranspose1dValues(tc.batch*outLen*tc.outC, .21), []int{tc.batch, outLen, tc.outC}, false)
			inputs := []*Tensor{x, w}
			if b != nil {
				inputs = append(inputs, b)
			}
			err := GradCheck(func(in ...*Tensor) *Tensor {
				bias := (*Tensor)(nil)
				if len(in) == 3 {
					bias = in[2]
				}
				return Sum(Mul(ConvTranspose1d(in[0], in[1], bias, tc.stride, tc.padding, tc.outputPadding), up), 0, 1, 2)
			}, inputs, 1e-3, 1e-2, 1e-2)
			if err != nil {
				t.Fatalf("GradCheck: %v", err)
			}
			x.Close()
			w.Close()
			if b != nil {
				b.Close()
			}
			up.Close()
		})
	}
}

func TestConvTranspose1dCPUEdgeCases(t *testing.T) {
	// outputPadding creates output positions that only receive bias.
	x := Must(convTranspose1dValues(1*1*2, .5), []int{1, 1, 2}, true)
	w := Must(convTranspose1dValues(2*3*1, .3), []int{2, 3, 1}, true)
	b := Must(convTranspose1dValues(3, .2), []int{3}, true)
	up := Must(convTranspose1dValues(1*2*3, .7), []int{1, 2, 3}, false)
	want := referenceConvTranspose1dCPU(x.Data, w.Data, b.Data, up.Data, 1, 1, 2, 3, 1, 2, 0, 1)
	y := ConvTranspose1d(x, w, b, 2, 0, 1)
	conv2dClose(t, "output", conv2dHost(t, y, false), want.y, 2e-5, 2e-5)
	loss := Sum(Mul(y, up), 0, 1, 2)
	if err := loss.Backward(); err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "dx", conv2dHost(t, x, true), want.dx, 3e-5, 3e-5)
	conv2dClose(t, "dw", conv2dHost(t, w, true), want.dw, 3e-5, 3e-5)
	conv2dClose(t, "db", conv2dHost(t, b, true), want.db, 3e-5, 3e-5)
	loss.ReleaseGraph()
	y.ReleaseGraph()
	x.Close()
	w.Close()
	b.Close()
	up.Close()
}

func TestConv1dGEMMStrideCPUGradCheck(t *testing.T) {
	cases := []struct {
		name                   string
		length, kernel, stride int
		padding, dilation      int
	}{
		{"k1_s1_p0_d1", 5, 1, 1, 0, 1},
		{"k1_s1_p0_d2", 5, 1, 1, 0, 2},
		{"k2_s2_p0", 6, 2, 2, 0, 1},
		{"k3_s2_p1", 7, 3, 2, 1, 1},
		{"k4_s3_p2_d2", 8, 4, 3, 2, 2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const batch, ci, co = 1, 2, 2
			outLen := (tc.length+2*tc.padding-tc.dilation*(tc.kernel-1)-1)/tc.stride + 1
			x := Must(convTranspose1dValues(batch*tc.length*ci, .43), []int{batch, tc.length, ci}, true)
			w := Must(convTranspose1dValues(co*ci*tc.kernel, .27), []int{co, ci, tc.kernel}, true)
			b := Must(convTranspose1dValues(co, .13), []int{co}, true)
			up := Must(convTranspose1dValues(batch*outLen*co, .33), []int{batch, outLen, co}, false)
			err := GradCheck(func(in ...*Tensor) *Tensor {
				return Sum(Mul(Conv1dGEMMStride(in[0], in[1], in[2], tc.stride, tc.padding, tc.dilation), up), 0, 1, 2)
			}, []*Tensor{x, w, b}, 1e-3, 1e-2, 1e-2)
			if err != nil {
				t.Fatalf("GradCheck: %v", err)
			}
			x.Close()
			w.Close()
			b.Close()
			up.Close()
		})
	}
}

func TestConv1dGEMMStrideCPUReferenceGrid(t *testing.T) {
	const length, ci, co = 9, 3, 4
	for _, batch := range []int{1, 4} {
		for _, kernel := range []int{1, 2, 3, 4, 5} {
			for _, stride := range []int{1, 2, 3} {
				for _, padding := range []int{0, 1, 2} {
					for _, dilation := range []int{1, 2} {
						span := dilation*(kernel-1) + 1
						if length+2*padding < span {
							continue
						}
						for _, withBias := range []bool{true, false} {
							t.Run("", func(t *testing.T) {
								outLen := (length+2*padding-span)/stride + 1
								xv := convTranspose1dValues(batch*length*ci, .41)
								wv := convTranspose1dValues(co*ci*kernel, .31)
								var bv []float32
								if withBias {
									bv = convTranspose1dValues(co, .17)
								}
								up := convTranspose1dValues(batch*outLen*co, .23)
								refBias := bv
								if refBias == nil {
									refBias = make([]float32, co)
								}
								wantY, wantX, wantW, wantB := naiveConv1d(xv, wv, refBias, up, batch, length, ci, co, kernel, stride, padding, dilation)
								x := Must(xv, []int{batch, length, ci}, true)
								w := Must(wv, []int{co, ci, kernel}, true)
								var b *Tensor
								if withBias {
									b = Must(bv, []int{co}, true)
								}
								upT := Must(up, []int{batch, outLen, co}, false)
								y := Conv1dGEMMStride(x, w, b, stride, padding, dilation)
								conv2dClose(t, "output", conv2dHost(t, y, false), wantY, 2e-5, 2e-5)
								loss := Sum(Mul(y, upT), 0, 1, 2)
								if err := loss.Backward(); err != nil {
									t.Fatal(err)
								}
								conv2dClose(t, "dx", conv2dHost(t, x, true), wantX, 3e-5, 3e-5)
								conv2dClose(t, "dw", conv2dHost(t, w, true), wantW, 3e-5, 3e-5)
								if b != nil {
									conv2dClose(t, "db", conv2dHost(t, b, true), wantB, 3e-5, 3e-5)
								}
								loss.ReleaseGraph()
								y.ReleaseGraph()
								x.Close()
								w.Close()
								if b != nil {
									b.Close()
								}
								upT.Close()
							})
						}
					}
				}
			}
		}
	}
}

func TestConv1dGEMMStrideCPUPackedCache(t *testing.T) {
	const batch, length, ci, co, kernel = 2, 8, 64, 64, 3
	for _, tc := range []struct {
		name                      string
		stride, padding, dilation int
	}{
		{"strided", 2, 1, 1},
		{"fast_k1", 1, 0, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			k := kernel
			if tc.name == "fast_k1" {
				k = 1
			}
			outLen := (length+2*tc.padding-tc.dilation*(k-1)-1)/tc.stride + 1
			xv := convTranspose1dValues(batch*length*ci, .37)
			wv := convTranspose1dValues(co*ci*k, .29)
			bv := convTranspose1dValues(co, .19)
			up := convTranspose1dValues(batch*outLen*co, .23)
			wantY, wantX, wantW, wantB := naiveConv1d(xv, wv, bv, up, batch, length, ci, co, k, tc.stride, tc.padding, tc.dilation)
			x := Must(xv, []int{batch, length, ci}, true)
			w := Must(wv, []int{co, ci, k}, true)
			b := Must(bv, []int{co}, true)
			for pass := 0; pass < 2; pass++ {
				x.ZeroGrad()
				w.ZeroGrad()
				b.ZeroGrad()
				y := Conv1dGEMMStride(x, w, b, tc.stride, tc.padding, tc.dilation)
				conv2dClose(t, "output", conv2dHost(t, y, false), wantY, 3e-5, 3e-5)
				loss := Sum(Mul(y, Must(up, y.Shape, false)), 0, 1, 2)
				if err := loss.Backward(); err != nil {
					t.Fatal(err)
				}
				conv2dClose(t, "dx", conv2dHost(t, x, true), wantX, 5e-5, 5e-5)
				conv2dClose(t, "dw", conv2dHost(t, w, true), wantW, 5e-5, 5e-5)
				conv2dClose(t, "db", conv2dHost(t, b, true), wantB, 5e-5, 5e-5)
				loss.ReleaseGraph()
				y.ReleaseGraph()
			}
			x.Close()
			w.Close()
			b.Close()
		})
	}
}

func TestConv1dGEMMCPUPackedCache(t *testing.T) {
	const batch, length, ci, co, kernel = 1, 8, 64, 64, 3
	half := kernel / 2
	outLen := length
	xv := convTranspose1dValues(batch*length*ci, .41)
	wv := convTranspose1dValues(co*ci*kernel, .29)
	bv := convTranspose1dValues(co, .19)
	up := convTranspose1dValues(batch*outLen*co, .23)
	wantY, wantX, wantW, wantB := naiveConv1d(xv, wv, bv, up, batch, length, ci, co, kernel, 1, half, 1)
	x := Must(xv, []int{batch, length, ci}, true)
	w := Must(wv, []int{co, ci, kernel}, true)
	b := Must(bv, []int{co}, true)
	for pass := 0; pass < 2; pass++ {
		x.ZeroGrad()
		w.ZeroGrad()
		b.ZeroGrad()
		y := Conv1dGEMM(x, w, b, 1)
		conv2dClose(t, "output", conv2dHost(t, y, false), wantY, 3e-5, 3e-5)
		loss := Sum(Mul(y, Must(up, y.Shape, false)), 0, 1, 2)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "dx", conv2dHost(t, x, true), wantX, 5e-5, 5e-5)
		conv2dClose(t, "dw", conv2dHost(t, w, true), wantW, 5e-5, 5e-5)
		conv2dClose(t, "db", conv2dHost(t, b, true), wantB, 5e-5, 5e-5)
		loss.ReleaseGraph()
		y.ReleaseGraph()
	}
	x.Close()
	w.Close()
	b.Close()
}

func BenchmarkConvTranspose1dCPU(b *testing.B) {
	const batch, inLen, inC, outC, kernel, stride, padding, outputPadding = 4, 64, 64, 64, 4, 2, 1, 0
	outLen := (inLen-1)*stride - 2*padding + kernel + outputPadding
	x := Must(make([]float32, batch*inLen*inC), []int{batch, inLen, inC}, true)
	w := Must(make([]float32, inC*outC*kernel), []int{inC, outC, kernel}, true)
	bias := Must(make([]float32, outC), []int{outC}, true)
	up := Must(make([]float32, batch*outLen*outC), []int{batch, outLen, outC}, false)
	b.Run("forward", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			y := ConvTranspose1d(x, w, bias, stride, padding, outputPadding)
			y.ReleaseGraph()
		}
	})
	b.Run("forward+backward", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			x.ZeroGrad()
			w.ZeroGrad()
			bias.ZeroGrad()
			y := ConvTranspose1d(x, w, bias, stride, padding, outputPadding)
			if err := y.BackwardWithGrad(up); err != nil {
				b.Fatal(err)
			}
			y.ReleaseGraph()
		}
	})
}

func BenchmarkConv1dStrideCPU(b *testing.B) {
	cases := []struct {
		name                 string
		xShape, wShape       []int
		stride, padding, dil int
	}{
		{"strided_k3_s2_p1", []int{4, 128, 64}, []int{64, 64, 3}, 2, 1, 1},
		{"fast_k1_s1_p0", []int{4, 128, 64}, []int{64, 64, 1}, 1, 0, 1},
	}
	for _, tc := range cases {
		conv := tc.wShape[2]
		span := tc.dil*(conv-1) + 1
		outLen := (tc.xShape[1]+2*tc.padding-span)/tc.stride + 1
		x := Must(make([]float32, numel(tc.xShape)), tc.xShape, true)
		w := Must(make([]float32, numel(tc.wShape)), tc.wShape, true)
		bias := Must(make([]float32, tc.wShape[0]), []int{tc.wShape[0]}, true)
		up := Must(make([]float32, tc.xShape[0]*outLen*tc.wShape[0]), []int{tc.xShape[0], outLen, tc.wShape[0]}, false)
		b.Run(tc.name+"/forward", func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				y := Conv1dGEMMStride(x, w, bias, tc.stride, tc.padding, tc.dil)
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
				y := Conv1dGEMMStride(x, w, bias, tc.stride, tc.padding, tc.dil)
				if err := y.BackwardWithGrad(up); err != nil {
					b.Fatal(err)
				}
				y.ReleaseGraph()
			}
		})
	}
}
