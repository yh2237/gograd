package autograd

import (
	"math"
	"slices"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func TestRMSNormLastNumerical(t *testing.T) {
	const eps float32 = 1e-5
	const rows, cols = 2, 4
	values := []float32{1, -2, 3, 4, -3, 1, 2, -1}
	weights := []float32{1, .5, 2, -1}
	shape := []int{rows, cols}

	want := make([]float32, len(values))
	for r := 0; r < rows; r++ {
		var sum float64
		for j := 0; j < cols; j++ {
			v := float64(values[r*cols+j])
			sum += v * v
		}
		inv := 1 / math.Sqrt(sum/cols+float64(eps))
		for j := 0; j < cols; j++ {
			want[r*cols+j] = float32(float64(values[r*cols+j]) * inv * float64(weights[j]))
		}
	}

	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		x := conv2dTestTensor(t, values, shape, device, true)
		w := conv2dTestTensor(t, weights, []int{cols}, device, true)
		y := RMSNormLast(x, w, eps)
		got := conv2dHost(t, y, false)
		conv2dClose(t, "RMSNormLast", got, want, 2e-5, 2e-5)

		loss := Sum(y, 0, 1)
		defer loss.ReleaseGraph()
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		gradX := conv2dHost(t, x, true)
		gradW := conv2dHost(t, w, true)

		evaluate := func(xv, wv []float32) float64 {
			px := conv2dTestTensor(t, xv, shape, device, false)
			pw := conv2dTestTensor(t, wv, []int{cols}, device, false)
			out := RMSNormLast(px, pw, eps)
			defer out.ReleaseGraph()
			var total float64
			for _, v := range conv2dHost(t, out, false) {
				total += float64(v)
			}
			return total
		}
		const step float32 = 1e-2
		for i := range values {
			plus, minus := slices.Clone(values), slices.Clone(values)
			plus[i] += step
			minus[i] -= step
			numeric := (evaluate(plus, weights) - evaluate(minus, weights)) / float64(plus[i]-minus[i])
			if diff := math.Abs(float64(gradX[i]) - numeric); diff > 2e-3+2e-3*math.Abs(numeric) {
				t.Fatalf("dx[%d] = %.9g, finite difference %.9g (diff %.9g)", i, gradX[i], numeric, diff)
			}
		}
		for j := range weights {
			plus, minus := slices.Clone(weights), slices.Clone(weights)
			plus[j] += step
			minus[j] -= step
			numeric := (evaluate(values, plus) - evaluate(values, minus)) / float64(plus[j]-minus[j])
			if diff := math.Abs(float64(gradW[j]) - numeric); diff > 2e-3+2e-3*math.Abs(numeric) {
				t.Fatalf("dw[%d] = %.9g, finite difference %.9g (diff %.9g)", j, gradW[j], numeric, diff)
			}
		}
	})
}

func BenchmarkRMSNormLast(b *testing.B) {
	xdata := make([]float32, 256*1024)
	wdata := make([]float32, 1024)
	for i := range wdata {
		wdata[i] = 1
	}
	x, _ := New(xdata, []int{256, 1024}, tensor.CPU, false)
	defer x.Close()
	w, _ := New(wdata, []int{1024}, tensor.CPU, false)
	defer w.Close()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		y := RMSNormLast(x, w, 1e-6)
		y.Close()
	}
}

func BenchmarkRMSNormLastCUDA(b *testing.B) {
	if !cuda.Available() {
		b.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		b.Fatal(err)
	}
	defer ctx.Close()
	xdata := make([]float32, 256*1024)
	wdata := make([]float32, 1024)
	for i := range wdata {
		wdata[i] = 1
	}
	x, err := New(xdata, []int{256, 1024}, tensor.CUDA, false)
	if err != nil {
		b.Fatal(err)
	}
	defer x.Close()
	w, err := New(wdata, []int{1024}, tensor.CUDA, false)
	if err != nil {
		b.Fatal(err)
	}
	defer w.Close()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		y := RMSNormLast(x, w, 1e-6)
		if _, err := y.ToHost(); err != nil {
			b.Fatal(err)
		}
		y.Close()
	}
}
