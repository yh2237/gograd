package autograd

import (
	"math"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func expectTensorExtraPanic(t *testing.T, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	fn()
}

func TestTensorExtraNormForwardBackward(t *testing.T) {
	data := []float32{1.5, -2.5, 3.5, -4.5, 5.5, -6.5}
	shape := []int{2, 3}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		for _, p := range []float32{1, 2, 3} {
			for _, keepdim := range []bool{false, true} {
				x := conv2dTestTensor(t, data, shape, device, true)
				y := Norm(x, p, 1, keepdim)
				wantShape := []int{2}
				if keepdim {
					wantShape = []int{2, 1}
				}
				if !slices.Equal(y.Shape, wantShape) {
					t.Fatalf("Norm p=%g keepdim=%v shape = %v, want %v", p, keepdim, y.Shape, wantShape)
				}
				got := conv2dHost(t, y, false)
				want := make([]float32, 2)
				for r := 0; r < 2; r++ {
					var sum float64
					for c := 0; c < 3; c++ {
						sum += math.Pow(math.Abs(float64(data[r*3+c])), float64(p))
					}
					want[r] = float32(math.Pow(sum, 1/float64(p)))
					if diff := math.Abs(float64(got[r] - want[r])); diff > 1e-4 {
						t.Fatalf("Norm p=%g keepdim=%v row %d = %g, want %g", p, keepdim, r, got[r], want[r])
					}
				}

				loss := SumAll(y)
				if err := loss.Backward(); err != nil {
					t.Fatal(err)
				}
				grad := conv2dHost(t, x, true)
				for r := 0; r < 2; r++ {
					var sum float64
					for c := 0; c < 3; c++ {
						sum += math.Pow(math.Abs(float64(data[r*3+c])), float64(p))
					}
					for c := 0; c < 3; c++ {
						v := float64(data[r*3+c])
						sign := 1.0
						if v < 0 {
							sign = -1
						}
						w := sign * math.Pow(math.Abs(v), float64(p-1)) * math.Pow(sum, 1/float64(p)-1)
						if math.Abs(float64(grad[r*3+c])-w) > 1e-3 {
							t.Fatalf("Norm p=%g keepdim=%v grad[%d] = %g, want %g", p, keepdim, r*3+c, grad[r*3+c], w)
						}
					}
				}
				loss.ReleaseGraph()
			}
		}
	})
}

func TestTensorExtraNormGradCheck(t *testing.T) {
	data := []float32{1.5, -2.5, 3.5, -4.5, 5.5, -6.5}
	x := Must(data, []int{2, 3}, true)
	defer x.Close()
	for _, p := range []float32{1, 2, 3} {
		for _, axis := range []int{0, 1, -1} {
			for _, keepdim := range []bool{false, true} {
				err := GradCheck(func(in ...*Tensor) *Tensor {
					return SumAll(Norm(in[0], p, axis, keepdim))
				}, []*Tensor{x}, 1e-3, 1e-2, 1e-2)
				if err != nil {
					t.Fatalf("Norm p=%g axis=%d keepdim=%v GradCheck: %v", p, axis, keepdim, err)
				}
			}
		}
	}
}

func TestTensorExtraPad1dForwardBackward(t *testing.T) {
	data := []float32{1, 2, 3, 4, 5, 6}
	shape := []int{2, 3}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		x := conv2dTestTensor(t, data, shape, device, true)
		y := Pad1d(x, 1, 2, -1)
		if !slices.Equal(y.Shape, []int{2, 6}) {
			t.Fatalf("Pad1d shape = %v, want [2 6]", y.Shape)
		}
		got := conv2dHost(t, y, false)
		want := []float32{-1, 1, 2, 3, -1, -1, -1, 4, 5, 6, -1, -1}
		conv2dClose(t, "Pad1d", got, want, 0, 0)

		w := conv2dTestTensor(t, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, []int{2, 6}, device, false)
		loss := SumAll(Mul(y, w))
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		grad := conv2dHost(t, x, true)
		conv2dClose(t, "Pad1d grad", grad, []float32{2, 3, 4, 8, 9, 10}, 1e-5, 1e-5)
		loss.ReleaseGraph()

		x1d := conv2dTestTensor(t, []float32{1, 2, 3}, []int{3}, device, true)
		y1d := Pad1d(x1d, 2, 1, 0)
		conv2dClose(t, "Pad1d 1D", conv2dHost(t, y1d, false), []float32{0, 0, 1, 2, 3, 0}, 0, 0)
		if !slices.Equal(y1d.Shape, []int{6}) {
			t.Fatalf("Pad1d 1D shape = %v, want [6]", y1d.Shape)
		}
		y1d.ReleaseGraph()

		same := Pad1d(x, 0, 0, -1)
		conv2dClose(t, "Pad1d identity", conv2dHost(t, same, false), data, 0, 0)
	})
}

func TestTensorExtraPad1dGradCheck(t *testing.T) {
	x := Must([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	defer x.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return SumAll(Pad1d(in[0], 1, 2, -1))
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Pad1d GradCheck: %v", err)
	}
}

func TestTensorExtraPad2dForwardBackward(t *testing.T) {
	data := []float32{1, 2, 3, 4, 5, 6}
	shape := []int{2, 3}
	want := []float32{
		-1, -1, -1, -1, -1,
		-1, -1, -1, -1, -1,
		-1, 1, 2, 3, -1,
		-1, 4, 5, 6, -1,
		-1, -1, -1, -1, -1,
	}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		x := conv2dTestTensor(t, data, shape, device, true)
		y := Pad2d(x, 1, 1, 2, 1, -1)
		if !slices.Equal(y.Shape, []int{5, 5}) {
			t.Fatalf("Pad2d shape = %v, want [5 5]", y.Shape)
		}
		conv2dClose(t, "Pad2d", conv2dHost(t, y, false), want, 0, 0)

		weights := make([]float32, 25)
		for i := range weights {
			weights[i] = float32(i + 1)
		}
		w := conv2dTestTensor(t, weights, []int{5, 5}, device, false)
		loss := SumAll(Mul(y, w))
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		grad := conv2dHost(t, x, true)
		conv2dClose(t, "Pad2d grad", grad, []float32{12, 13, 14, 17, 18, 19}, 1e-5, 1e-5)
		loss.ReleaseGraph()

		x3d := conv2dTestTensor(t, data, []int{1, 2, 3}, device, true)
		y3d := Pad2d(x3d, 1, 1, 2, 1, -1)
		if !slices.Equal(y3d.Shape, []int{1, 5, 5}) {
			t.Fatalf("Pad2d 3D shape = %v, want [1 5 5]", y3d.Shape)
		}
		conv2dClose(t, "Pad2d 3D", conv2dHost(t, y3d, false), want, 0, 0)
		y3d.ReleaseGraph()

		same := Pad2d(x, 0, 0, 0, 0, -1)
		conv2dClose(t, "Pad2d identity", conv2dHost(t, same, false), data, 0, 0)
	})
}

func TestTensorExtraPad2dGradCheck(t *testing.T) {
	x := Must([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	defer x.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return SumAll(Pad2d(in[0], 1, 1, 2, 1, -1))
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Pad2d GradCheck: %v", err)
	}
}

func TestTensorExtraCumSumForwardBackward(t *testing.T) {
	data := []float32{1, 2, 3, 4, 5, 6}
	x := Must(data, []int{2, 3}, true)
	defer x.Close()

	y := CumSum(x, 1)
	if !slices.Equal(y.Shape, []int{2, 3}) {
		t.Fatalf("CumSum shape = %v, want [2 3]", y.Shape)
	}
	conv2dClose(t, "CumSum axis 1", conv2dHost(t, y, false), []float32{1, 3, 6, 4, 9, 15}, 0, 0)
	yNeg := CumSum(x, -1)
	conv2dClose(t, "CumSum axis -1", conv2dHost(t, yNeg, false), []float32{1, 3, 6, 4, 9, 15}, 0, 0)
	yNeg.ReleaseGraph()
	y0 := CumSum(x, 0)
	conv2dClose(t, "CumSum axis 0", conv2dHost(t, y0, false), []float32{1, 2, 3, 5, 7, 9}, 0, 0)
	y0.ReleaseGraph()

	w := Must([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, false)
	defer w.Close()
	loss := SumAll(Mul(y, w))
	if err := loss.Backward(); err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "CumSum grad", conv2dHost(t, x, true), []float32{6, 5, 3, 15, 11, 6}, 1e-5, 1e-5)
	loss.ReleaseGraph()

	x3 := Must([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, []int{2, 2, 3}, true)
	defer x3.Close()
	y3 := CumSum(x3, 1)
	conv2dClose(t, "CumSum 3D", conv2dHost(t, y3, false), []float32{1, 2, 3, 5, 7, 9, 7, 8, 9, 17, 19, 21}, 0, 0)
	y3.ReleaseGraph()
}

func TestTensorExtraCumSumGradCheck(t *testing.T) {
	x := Must([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	defer x.Close()
	w := Must([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, false)
	defer w.Close()
	for _, axis := range []int{0, 1, -1} {
		err := GradCheck(func(in ...*Tensor) *Tensor {
			return SumAll(Mul(CumSum(in[0], axis), w))
		}, []*Tensor{x}, 1e-3, 1e-2, 1e-2)
		if err != nil {
			t.Fatalf("CumSum axis=%d GradCheck: %v", axis, err)
		}
	}

	x3 := Must([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, []int{2, 2, 3}, true)
	defer x3.Close()
	w3 := Must([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, []int{2, 2, 3}, false)
	defer w3.Close()
	err := GradCheck(func(in ...*Tensor) *Tensor {
		return SumAll(Mul(CumSum(in[0], 1), w3))
	}, []*Tensor{x3}, 1e-3, 1e-2, 1e-2)
	if err != nil {
		t.Fatalf("CumSum 3D GradCheck: %v", err)
	}
}

func TestTensorExtraTopKForwardBackward(t *testing.T) {
	data := []float32{3, 1, 4, 2, 9, 7, 8, 6}
	shape := []int{2, 4}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		for _, largest := range []bool{true, false} {
			x := conv2dTestTensor(t, data, shape, device, true)
			y, idx := TopK(x, 2, -1, largest)
			if !slices.Equal(y.Shape, []int{2, 2}) {
				t.Fatalf("TopK shape = %v, want [2 2]", y.Shape)
			}
			var wantVals []float32
			var wantIdx []int
			if largest {
				wantVals = []float32{4, 3, 9, 8}
				wantIdx = []int{2, 0, 0, 2}
			} else {
				wantVals = []float32{1, 2, 6, 7}
				wantIdx = []int{1, 3, 3, 1}
			}
			if !slices.Equal(idx, wantIdx) {
				t.Fatalf("TopK largest=%v indices = %v, want %v", largest, idx, wantIdx)
			}
			conv2dClose(t, "TopK", conv2dHost(t, y, false), wantVals, 0, 0)

			weights := []float32{10, 20, 30, 40}
			w := conv2dTestTensor(t, weights, []int{2, 2}, device, false)
			loss := SumAll(Mul(y, w))
			if err := loss.Backward(); err != nil {
				t.Fatal(err)
			}
			grad := conv2dHost(t, x, true)
			for o := 0; o < 2; o++ {
				for c := 0; c < 4; c++ {
					var want float32
					for p := 0; p < 2; p++ {
						if idx[o*2+p] == c {
							want += weights[o*2+p]
						}
					}
					if grad[o*4+c] != want {
						t.Fatalf("TopK largest=%v grad[%d,%d] = %g, want %g", largest, o, c, grad[o*4+c], want)
					}
				}
			}
			loss.ReleaseGraph()
		}

		x3 := conv2dTestTensor(t, []float32{5, 1, 9, 2, 8, 3, 7, 4, 6, 1, 9, 2}, []int{2, 2, 3}, device, true)
		y3, idx3 := TopK(x3, 1, 1, true)
		if !slices.Equal(y3.Shape, []int{2, 1, 3}) {
			t.Fatalf("TopK 3D shape = %v, want [2 1 3]", y3.Shape)
		}
		if !slices.Equal(idx3, []int{0, 1, 0, 0, 1, 0}) {
			t.Fatalf("TopK 3D indices = %v", idx3)
		}
		conv2dClose(t, "TopK 3D", conv2dHost(t, y3, false), []float32{5, 8, 9, 7, 9, 6}, 0, 0)
		y3.ReleaseGraph()

		y3b, idx3b := TopK(x3, 2, -2, false)
		if !slices.Equal(y3b.Shape, []int{2, 2, 3}) {
			t.Fatalf("TopK 3D bottom shape = %v, want [2 2 3]", y3b.Shape)
		}
		if !slices.Equal(idx3b, []int{1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0}) {
			t.Fatalf("TopK 3D bottom indices = %v", idx3b)
		}
		conv2dClose(t, "TopK 3D bottom", conv2dHost(t, y3b, false), []float32{2, 1, 3, 5, 8, 9, 1, 4, 2, 7, 9, 6}, 0, 0)
		y3b.ReleaseGraph()
	})
}

func TestTensorExtraTopKGradCheck(t *testing.T) {
	x := Must([]float32{3, 1, 4, 2, 9, 7, 8, 6}, []int{2, 4}, true)
	defer x.Close()
	for _, largest := range []bool{true, false} {
		err := GradCheck(func(in ...*Tensor) *Tensor {
			y, _ := TopK(in[0], 2, -1, largest)
			return SumAll(y)
		}, []*Tensor{x}, 1e-3, 1e-2, 1e-2)
		if err != nil {
			t.Fatalf("TopK largest=%v GradCheck: %v", largest, err)
		}
	}

	x3 := Must([]float32{5, 1, 9, 2, 8, 3, 7, 4, 6, 1, 9, 2}, []int{2, 2, 3}, true)
	defer x3.Close()
	for _, largest := range []bool{true, false} {
		err := GradCheck(func(in ...*Tensor) *Tensor {
			y, _ := TopK(in[0], 1, -2, largest)
			return SumAll(y)
		}, []*Tensor{x3}, 1e-3, 1e-2, 1e-2)
		if err != nil {
			t.Fatalf("TopK 3D largest=%v GradCheck: %v", largest, err)
		}
	}
}

func TestTensorExtraPanics(t *testing.T) {
	x := Must([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	defer x.Close()
	scalar := Must([]float32{1}, nil, true)
	defer scalar.Close()
	x1d := Must([]float32{1, 2, 3}, []int{3}, true)
	defer x1d.Close()

	expectTensorExtraPanic(t, func() { Norm(x, 0, 1, false) })
	expectTensorExtraPanic(t, func() { Norm(x, -1, 1, false) })
	expectTensorExtraPanic(t, func() { Norm(x, 2, 2, false) })
	expectTensorExtraPanic(t, func() { Norm(x, 2, -3, false) })

	expectTensorExtraPanic(t, func() { Pad1d(scalar, 1, 1, 0) })
	expectTensorExtraPanic(t, func() { Pad1d(x, -1, 1, 0) })
	expectTensorExtraPanic(t, func() { Pad1d(x, 1, -1, 0) })

	expectTensorExtraPanic(t, func() { Pad2d(x1d, 1, 1, 1, 1, 0) })
	expectTensorExtraPanic(t, func() { Pad2d(x, -1, 1, 1, 1, 0) })
	expectTensorExtraPanic(t, func() { Pad2d(x, 1, -1, 1, 1, 0) })
	expectTensorExtraPanic(t, func() { Pad2d(x, 1, 1, -1, 1, 0) })
	expectTensorExtraPanic(t, func() { Pad2d(x, 1, 1, 1, -1, 0) })

	expectTensorExtraPanic(t, func() { CumSum(x, 2) })
	expectTensorExtraPanic(t, func() { CumSum(x, -3) })

	expectTensorExtraPanic(t, func() { TopK(x, 0, 1, true) })
	expectTensorExtraPanic(t, func() { TopK(x, 4, 1, true) })
	expectTensorExtraPanic(t, func() { TopK(x, 1, 2, true) })
	expectTensorExtraPanic(t, func() { TopK(scalar, 1, 0, true) })
}
