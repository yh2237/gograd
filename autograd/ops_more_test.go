package autograd

import (
	"math"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func expectOpsMorePanic(t *testing.T, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	fn()
}

func TestMishHardswishHardsigmoidForwardBackward(t *testing.T) {
	values := []float32{-4, -3, -2.5, -1, -0.2, 0, 0.3, 1.2, 2.7, 3, 5}
	wantMish := func(x float64) float64 {
		sp := math.Log1p(math.Exp(-math.Abs(x))) + math.Max(x, 0)
		return x * math.Tanh(sp)
	}
	wantHardswish := func(x float64) float64 {
		return x * math.Min(math.Max(x+3, 0), 6) / 6
	}
	wantHardsigmoid := func(x float64) float64 {
		return math.Min(math.Max(x+3, 0), 6) / 6
	}

	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		x := conv2dTestTensor(t, values, []int{len(values)}, device, true)
		for _, tc := range []struct {
			name string
			fn   func(*Tensor) *Tensor
			want func(float64) float64
		}{
			{"mish", Mish, wantMish},
			{"hardswish", Hardswish, wantHardswish},
			{"hardsigmoid", Hardsigmoid, wantHardsigmoid},
		} {
			y := tc.fn(x)
			if device == tensor.CUDA && (y.Buffer() == nil || y.Data != nil) {
				t.Fatalf("%s staged CUDA output on host", tc.name)
			}
			got := conv2dHost(t, y, false)
			for i, v := range values {
				w := tc.want(float64(v))
				if math.Abs(float64(got[i])-w) > 1e-5 {
					t.Fatalf("%s(%g) = %g, want %g", tc.name, v, got[i], w)
				}
			}
			y.ReleaseGraph()
		}
	})

	gradValues := []float32{-4, -2.5, -1, -0.2, 0, 0.3, 1.2, 2.7, 5}
	x0 := Must(gradValues, []int{len(gradValues)}, true)
	defer x0.Close()
	for _, tc := range []struct {
		name string
		fn   func(*Tensor) *Tensor
	}{
		{"Mish", Mish},
		{"Hardswish", Hardswish},
		{"Hardsigmoid", Hardsigmoid},
	} {
		t.Run(tc.name+"GradCheck", func(t *testing.T) {
			if err := GradCheck(func(in ...*Tensor) *Tensor {
				return Sum(tc.fn(in[0]), 0)
			}, []*Tensor{x0}, 1e-3, 1e-2, 1e-2); err != nil {
				t.Fatalf("%s GradCheck: %v", tc.name, err)
			}
		})
	}
}

func TestRepeatForwardBackward(t *testing.T) {
	data := []float32{1, 2, 3, 4}
	x := Must(data, []int{2, 2}, true)
	defer x.Close()

	y := Repeat(x, 2, 3)
	defer y.ReleaseGraph()
	if !slices.Equal(y.Shape, []int{4, 6}) {
		t.Fatalf("Repeat shape = %v, want [4 6]", y.Shape)
	}
	got := conv2dHost(t, y, false)
	want := []float32{
		1, 2, 1, 2, 1, 2,
		3, 4, 3, 4, 3, 4,
		1, 2, 1, 2, 1, 2,
		3, 4, 3, 4, 3, 4,
	}
	conv2dClose(t, "Repeat", got, want, 0, 0)

	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(Repeat(in[0], 2, 3), 0, 1)
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Repeat GradCheck: %v", err)
	}

	same := Repeat(x, 1, 1)
	defer same.ReleaseGraph()
	conv2dClose(t, "Repeat identity", conv2dHost(t, same, false), data, 0, 0)

	expectOpsMorePanic(t, func() { Repeat(x, 2) })
	expectOpsMorePanic(t, func() { Repeat(x, 2, 0) })
	expectOpsMorePanic(t, func() { Repeat(x, 2, -1) })
}

func TestRepeatCUDA(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		data := []float32{1, 2, 3, 4}
		x := conv2dTestTensor(t, data, []int{2, 2}, device, true)
		y := Repeat(x, 2, 3)
		got := conv2dHost(t, y, false)
		want := []float32{
			1, 2, 1, 2, 1, 2,
			3, 4, 3, 4, 3, 4,
			1, 2, 1, 2, 1, 2,
			3, 4, 3, 4, 3, 4,
		}
		conv2dClose(t, "Repeat", got, want, 0, 0)
		loss := Sum(y, 0, 1)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		grad := conv2dHost(t, x, true)
		for i := range grad {
			if math.Abs(float64(grad[i]-6)) > 1e-5 {
				t.Fatalf("Repeat grad[%d] = %v, want 6", i, grad[i])
			}
		}
		loss.ReleaseGraph()
	})
}

func TestFlipForwardBackward(t *testing.T) {
	data := []float32{1, 2, 3, 4, 5, 6}
	x := Must(data, []int{2, 3}, true)
	defer x.Close()

	y := Flip(x, 0, -1)
	defer y.ReleaseGraph()
	if !slices.Equal(y.Shape, []int{2, 3}) {
		t.Fatalf("Flip shape = %v, want [2 3]", y.Shape)
	}
	want := []float32{6, 5, 4, 3, 2, 1}
	conv2dClose(t, "Flip", conv2dHost(t, y, false), want, 0, 0)

	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(Flip(in[0], 0, -1), 0, 1)
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Flip GradCheck: %v", err)
	}

	identity := Flip(x)
	defer identity.ReleaseGraph()
	conv2dClose(t, "Flip no axes", conv2dHost(t, identity, false), data, 0, 0)

	expectOpsMorePanic(t, func() { Flip(x, 2) })
	expectOpsMorePanic(t, func() { Flip(x, -3) })
	expectOpsMorePanic(t, func() { Flip(x, 0, -2) })
}

func TestFlipCUDA(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		data := []float32{1, 2, 3, 4, 5, 6}
		x := conv2dTestTensor(t, data, []int{2, 3}, device, true)
		y := Flip(x, 1)
		conv2dClose(t, "Flip", conv2dHost(t, y, false), []float32{3, 2, 1, 6, 5, 4}, 0, 0)
		loss := Sum(y, 0, 1)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		grad := conv2dHost(t, x, true)
		for i := range grad {
			if math.Abs(float64(grad[i]-1)) > 1e-5 {
				t.Fatalf("Flip grad[%d] = %v, want 1", i, grad[i])
			}
		}
		loss.ReleaseGraph()
	})
}
