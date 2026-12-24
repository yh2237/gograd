package autograd

import (
	"math"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func instanceNormReference(x []float32, shape []int, w, b []float32, eps float32) []float32 {
	n, c := shape[0], shape[1]
	spatial := len(x) / (n * c)
	out := make([]float32, len(x))
	for item := 0; item < n*c; item++ {
		base := item * spatial
		var sum float64
		for j := 0; j < spatial; j++ {
			sum += float64(x[base+j])
		}
		mu := sum / float64(spatial)
		var squares float64
		for j := 0; j < spatial; j++ {
			d := float64(x[base+j]) - mu
			squares += d * d
		}
		inv := 1 / math.Sqrt(squares/float64(spatial)+float64(eps))
		ch := item % c
		gamma, beta := 1.0, 0.0
		if w != nil {
			gamma = float64(w[ch])
		}
		if b != nil {
			beta = float64(b[ch])
		}
		for j := 0; j < spatial; j++ {
			out[base+j] = float32(((float64(x[base+j])-mu)*inv)*gamma + beta)
		}
	}
	return out
}

func instanceNormValues(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(math.Sin(float64(i)*1.37)) + float32(i%5)*0.3 - 0.4
	}
	return out
}

func instanceNormDeviceRun(t *testing.T, device tensor.Device, shape []int, values, wv, bv, up []float32, eps float32) ([]float32, []float32, []float32, []float32) {
	t.Helper()
	x := conv2dTestTensor(t, values, shape, device, true)
	var w, b *Tensor
	if wv != nil {
		w = conv2dTestTensor(t, wv, []int{shape[1]}, device, true)
	}
	if bv != nil {
		b = conv2dTestTensor(t, bv, []int{shape[1]}, device, true)
	}
	y := InstanceNorm(x, w, b, eps)
	out := conv2dHost(t, y, false)
	upstream := conv2dTestTensor(t, up, shape, device, false)
	loss := weightedSum(y, upstream)
	if err := loss.Backward(); err != nil {
		t.Fatal(err)
	}
	loss.ReleaseGraph()
	dx := conv2dHost(t, x, true)
	var dw, db []float32
	if w != nil {
		dw = conv2dHost(t, w, true)
	}
	if b != nil {
		db = conv2dHost(t, b, true)
	}
	return out, dx, dw, db
}

func TestInstanceNormNumerical(t *testing.T) {
	const eps float32 = 1e-5
	cases := []struct {
		name  string
		shape []int
		w, b  []float32
	}{
		{"3d-affine", []int{2, 3, 9}, []float32{1.2, -0.5, 2}, []float32{0.1, 0.2, -0.3}},
		{"4d-affine", []int{2, 3, 2, 5}, []float32{0.7, 1.5, -1.1}, []float32{-0.2, 0.4, 0.1}},
		{"3d-no-affine", []int{2, 2, 5}, nil, nil},
		{"4d-no-affine", []int{1, 2, 2, 4}, nil, nil},
		{"spatial-one", []int{2, 3, 1, 1}, []float32{1.2, -0.5, 2}, []float32{0.1, 0.2, -0.3}},
	}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				values := instanceNormValues(numel(tc.shape))
				up := make([]float32, len(values))
				for i := range up {
					up[i] = float32(math.Cos(float64(i)*0.73)) + 0.15
				}
				y, dx, dw, db := instanceNormDeviceRun(t, device, tc.shape, values, tc.w, tc.b, up, eps)
				want := instanceNormReference(values, tc.shape, tc.w, tc.b, eps)
				conv2dClose(t, "InstanceNorm output", y, want, 3e-5, 3e-5)
				if device == tensor.CUDA {
					_, cpuDX, cpuDW, cpuDB := instanceNormDeviceRun(t, tensor.CPU, tc.shape, values, tc.w, tc.b, up, eps)
					conv2dClose(t, "InstanceNorm dx", dx, cpuDX, 2e-5, 4e-5)
					if tc.w != nil {
						conv2dClose(t, "InstanceNorm dw", dw, cpuDW, 2e-5, 4e-5)
					}
					if tc.b != nil {
						conv2dClose(t, "InstanceNorm db", db, cpuDB, 2e-5, 4e-5)
					}
				}
			})
		}
	})
}

func TestInstanceNormGradCheck(t *testing.T) {
	const eps float32 = 1e-5
	cases := []struct {
		name   string
		shape  []int
		affine bool
	}{
		{"3d-affine", []int{2, 2, 5}, true},
		{"4d-affine", []int{1, 2, 2, 2}, true},
		{"3d-no-affine", []int{2, 2, 5}, false},
		{"4d-no-affine", []int{2, 2, 2, 2}, false},
		{"spatial-one", []int{1, 2, 1, 1}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := Must(instanceNormValues(numel(tc.shape)), tc.shape, true)
			defer x.Close()
			inputs := []*Tensor{x}
			var w, b *Tensor
			if tc.affine {
				w = Must([]float32{1.3, -0.6}, []int{2}, true)
				b = Must([]float32{0.2, -0.1}, []int{2}, true)
				defer w.Close()
				defer b.Close()
				inputs = append(inputs, w, b)
			}
			err := GradCheck(func(in ...*Tensor) *Tensor {
				if tc.affine {
					return SumAll(InstanceNorm(in[0], in[1], in[2], eps))
				}
				return SumAll(InstanceNorm(in[0], nil, nil, eps))
			}, inputs, 1e-3, 1e-2, 1e-2)
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestInstanceNormValidationAndDefaultEps(t *testing.T) {
	values := []float32{1, 2, 3, 4, 5, 6}
	expectPanic := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s did not panic", name)
			}
		}()
		fn()
	}
	x2d := conv2dTestTensor(t, values, []int{2, 3}, tensor.CPU, false)
	expectPanic("rank 2", func() { InstanceNorm(x2d, nil, nil, 1e-5) })
	x := conv2dTestTensor(t, values, []int{1, 2, 3}, tensor.CPU, false)
	badW := conv2dTestTensor(t, []float32{1, 2, 3}, []int{3}, tensor.CPU, false)
	expectPanic("weight shape", func() { InstanceNorm(x, badW, nil, 1e-5) })
	expectPanic("negative eps", func() { InstanceNorm(x, nil, nil, -1) })
	y0 := InstanceNorm(x, nil, nil, 0)
	y1 := InstanceNorm(x, nil, nil, 1e-5)
	conv2dClose(t, "default eps", conv2dHost(t, y0, false), conv2dHost(t, y1, false), 0, 0)
	y0.ReleaseGraph()
	y1.ReleaseGraph()
}

func TestInstanceNormLayer(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		for _, affine := range []bool{true, false} {
			name := "no-affine"
			if affine {
				name = "affine"
			}
			t.Run(name, func(t *testing.T) {
				layer, err := NewInstanceNormLayer(3, affine, 0, device)
				if err != nil {
					t.Fatal(err)
				}
				defer layer.Close()
				if layer.Eps != 1e-5 {
					t.Fatalf("default eps = %v", layer.Eps)
				}
				params := layer.Parameters()
				root := &Module{Children: []NamedModule{{Name: "norm", Module: layer.StateModule()}}}
				state := root.StateDict()
				if affine {
					if len(params) != 2 || len(state) != 2 {
						t.Fatalf("affine parameters = %+v state=%v", params, state)
					}
					if _, ok := state["norm.weight"]; !ok {
						t.Fatalf("missing norm.weight in %v", state)
					}
					if _, ok := state["norm.bias"]; !ok {
						t.Fatalf("missing norm.bias in %v", state)
					}
					conv2dClose(t, "weight init", conv2dHost(t, layer.Weight, false), []float32{1, 1, 1}, 0, 0)
					conv2dClose(t, "bias init", conv2dHost(t, layer.Bias, false), []float32{0, 0, 0}, 0, 0)
				} else if len(params) != 0 || len(state) != 0 || layer.Weight != nil || layer.Bias != nil {
					t.Fatalf("no-affine layer has parameters %+v %v", params, state)
				}
				values := instanceNormValues(2 * 3 * 4)
				x := conv2dTestTensor(t, values, []int{2, 3, 4}, device, true)
				y := layer.Forward(x)
				want := InstanceNorm(x, layer.Weight, layer.Bias, layer.Eps)
				conv2dClose(t, "layer forward", conv2dHost(t, y, false), conv2dHost(t, want, false), 0, 0)
				y.ReleaseGraph()
				want.ReleaseGraph()
			})
		}
	})
	if _, err := NewInstanceNormLayer(0, true, 1e-5, tensor.CPU); err == nil {
		t.Fatal("NewInstanceNormLayer accepted zero channels")
	}
	if _, err := NewInstanceNormLayer(3, true, -1, tensor.CPU); err == nil {
		t.Fatal("NewInstanceNormLayer accepted negative eps")
	}
}
