package autograd

import (
	"math"
	"math/rand"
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
