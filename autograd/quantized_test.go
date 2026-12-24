package autograd

import (
	"math"
	"math/rand"
	"runtime"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func TestQuantizedLinearInt8Parity(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	lin, err := NewLinearLayer(37, 23, tensor.CPU, rng)
	if err != nil {
		t.Fatal(err)
	}
	qLin, err := lin.QuantizeInt8()
	if err != nil {
		t.Fatal(err)
	}
	xData := make([]float32, 3*5*37)
	for i := range xData {
		xData[i] = float32(rng.NormFloat64()) * 0.5
	}
	x, err := New(xData, []int{3, 5, 37}, tensor.CPU, false)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()

	var wantY, gotAVX, gotPure *Tensor
	NoGrad(func() {
		wantY = lin.Forward(x)
		gotAVX = qLin.Forward(x)
		orig := useCPUAVX2
		useCPUAVX2 = false
		gotPure = qLin.Forward(x)
		useCPUAVX2 = orig
	})
	defer wantY.Close()
	defer gotAVX.Close()
	defer gotPure.Close()

	for i := range wantY.Data {
		if math.Abs(float64(gotAVX.Data[i]-gotPure.Data[i])) > 1e-5 {
			t.Fatalf("AVX vs Pure mismatch at %d: avx=%g pure=%g", i, gotAVX.Data[i], gotPure.Data[i])
		}
		if math.Abs(float64(gotAVX.Data[i]-wantY.Data[i])) > 3e-2 {
			t.Fatalf("Q8 vs F32 mismatch at %d: q8=%g f32=%g", i, gotAVX.Data[i], wantY.Data[i])
		}
	}
}

func TestQuantizedLinearForwardBatched(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	lin, err := NewLinearLayer(128, 96, tensor.CPU, rng)
	if err != nil {
		t.Fatal(err)
	}
	qLin, err := lin.QuantizeInt8()
	if err != nil {
		t.Fatal(err)
	}
	qNoBias, err := QuantizeRowInt8(lin.Weight, nil)
	if err != nil {
		t.Fatal(err)
	}
	const rows = 257
	xData := make([]float32, rows*128)
	for i := range xData {
		xData[i] = float32(rng.NormFloat64()) * 0.5
	}
	x, err := New(xData, []int{rows, 128}, tensor.CPU, false)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	y := qLin.Forward(x)
	defer y.ReleaseGraph()
	if len(y.Shape) != 2 || y.Shape[0] != rows || y.Shape[1] != 96 {
		t.Fatalf("shape = %v, want [%d 96]", y.Shape, rows)
	}
	yNoBias := qNoBias.Forward(x)
	defer yNoBias.ReleaseGraph()
	for r := 0; r < rows; r++ {
		for o := 0; o < 96; o++ {
			idx := r*96 + o
			if diff := math.Abs(float64(yNoBias.Data[idx] - (y.Data[idx] - lin.Bias.Data[o]))); diff > 1e-5 {
				t.Fatalf("no-bias mismatch at [%d,%d]: diff=%g", r, o, diff)
			}
		}
	}

	prev := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(prev)
	serial := qLin.Forward(x)
	defer serial.ReleaseGraph()
	for i := range y.Data {
		if y.Data[i] != serial.Data[i] {
			t.Fatalf("parallel vs serial mismatch at %d: %g != %g", i, y.Data[i], serial.Data[i])
		}
	}
}

func benchmarkQuantizedLinearForward(b *testing.B, rows, inF, outF int) {
	rng := rand.New(rand.NewSource(11))
	lin, err := NewLinearLayer(inF, outF, tensor.CPU, rng)
	if err != nil {
		b.Fatal(err)
	}
	qLin, err := lin.QuantizeInt8()
	if err != nil {
		b.Fatal(err)
	}
	xData := make([]float32, rows*inF)
	for i := range xData {
		xData[i] = float32(rng.NormFloat64()) * 0.5
	}
	x, err := New(xData, []int{rows, inF}, tensor.CPU, false)
	if err != nil {
		b.Fatal(err)
	}
	defer x.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		y := qLin.Forward(x)
		y.ReleaseGraph()
	}
}

func BenchmarkQuantizedLinearForward(b *testing.B) {
	b.Run("rows16", func(b *testing.B) { benchmarkQuantizedLinearForward(b, 16, 512, 512) })
	b.Run("rows512", func(b *testing.B) { benchmarkQuantizedLinearForward(b, 512, 512, 512) })
}
