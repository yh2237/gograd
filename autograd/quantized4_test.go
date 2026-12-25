package autograd

import (
	"math"
	"math/rand"
	"path/filepath"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func TestQuantizedLinear4ParityAndEdgeShapes(t *testing.T) {
	cases := []struct {
		name      string
		rows      int
		inF       int
		outF      int
		groupSize int
		withBias  bool
	}{
		{"m1_unaligned", 1, 37, 23, 32, true},
		{"m3_aligned", 3, 64, 33, 32, false},
		{"m4_g16", 4, 75, 29, 16, true},
		{"m17_g64", 17, 128, 64, 64, true},
		{"small_in", 2, 7, 5, 16, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(42))
			lin, err := NewLinearLayer(tc.inF, tc.outF, tensor.CPU, rng)
			if err != nil {
				t.Fatal(err)
			}
			var bias *Tensor
			if tc.withBias {
				bias = lin.Bias
			}
			q4, err := QuantizeGroupInt4(lin.Weight, bias, tc.groupSize)
			if err != nil {
				t.Fatal(err)
			}
			xData := make([]float32, tc.rows*tc.inF)
			for i := range xData {
				xData[i] = float32(rng.NormFloat64()) * 0.5
			}
			x := conv2dTestTensor(t, xData, []int{tc.rows, tc.inF}, tensor.CPU, false)

			var wantY, gotAVX, gotPure *Tensor
			NoGrad(func() {
				if tc.withBias {
					wantY = lin.Forward(x)
				} else {
					wantY = matMulTransB(x, lin.Weight)
				}
				gotAVX = q4.Forward(x)
				orig := useCPUAVX2
				useCPUAVX2 = false
				gotPure = q4.Forward(x)
				useCPUAVX2 = orig
			})
			defer wantY.ReleaseGraph()
			defer gotAVX.ReleaseGraph()
			defer gotPure.ReleaseGraph()

			for i := range wantY.Data {
				if math.Abs(float64(gotAVX.Data[i]-gotPure.Data[i])) > 1e-5 {
					t.Fatalf("AVX vs pure mismatch at %d: avx=%g pure=%g", i, gotAVX.Data[i], gotPure.Data[i])
				}
				if math.Abs(float64(gotAVX.Data[i]-wantY.Data[i])) > 0.35 {
					t.Fatalf("Q4 vs F32 error too large at %d: q4=%g f32=%g", i, gotAVX.Data[i], wantY.Data[i])
				}
			}
		})
	}
}

func TestQuantizedLinearSaveLoadAndBulk(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	l1, err := NewLinearLayer(75, 29, tensor.CPU, rng)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := NewLinearLayer(64, 32, tensor.CPU, rng)
	if err != nil {
		t.Fatal(err)
	}
	layers := map[string]*LinearLayer{"a": l1, "b": l2}
	q8Map, err := QuantizeLinearLayersInt8(layers)
	if err != nil {
		t.Fatal(err)
	}
	q4Map, err := QuantizeLinearLayersInt4(layers, 32)
	if err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	p8 := filepath.Join(dir, "a.ggq8")
	p4 := filepath.Join(dir, "a.ggq4")
	if err := q8Map["a"].SaveFile(p8); err != nil {
		t.Fatal(err)
	}
	if err := q4Map["a"].SaveFile(p4); err != nil {
		t.Fatal(err)
	}
	loaded8, err := LoadQuantizedLinear(p8)
	if err != nil {
		t.Fatal(err)
	}
	loaded4, err := LoadQuantizedLinear4(p4)
	if err != nil {
		t.Fatal(err)
	}

	xData := make([]float32, 1*75)
	for i := range xData {
		xData[i] = float32(i%11-5) * 0.1
	}
	x := conv2dTestTensor(t, xData, []int{1, 75}, tensor.CPU, false)

	y8a := q8Map["a"].Forward(x)
	defer y8a.ReleaseGraph()
	y8b := loaded8.Forward(x)
	defer y8b.ReleaseGraph()
	conv2dClose(t, "q8 reload", y8b.Data, y8a.Data, 0, 0)

	// Verify INT8 m=1 o4 AVX matches pure scalar.
	orig := useCPUAVX2
	useCPUAVX2 = false
	y8Pure := loaded8.Forward(x)
	useCPUAVX2 = orig
	defer y8Pure.ReleaseGraph()
	conv2dClose(t, "q8 m1 avx vs pure", y8b.Data, y8Pure.Data, 1e-5, 1e-5)

	y4a := q4Map["a"].Forward(x)
	defer y4a.ReleaseGraph()
	y4b := loaded4.Forward(x)
	defer y4b.ReleaseGraph()
	conv2dClose(t, "q4 reload", y4b.Data, y4a.Data, 0, 0)

	if _, err := LoadQuantizedLinear(p4); err == nil {
		t.Fatal("expected error loading q4 file as q8")
	}
	if _, err := LoadQuantizedLinear4(p8); err == nil {
		t.Fatal("expected error loading q8 file as q4")
	}
}

func TestMatMulRank1Support(t *testing.T) {
	t.Run("1d_1d", func(t *testing.T) {
		a := conv2dTestTensor(t, []float32{1, 2, 3}, []int{3}, tensor.CPU, true)
		b := conv2dTestTensor(t, []float32{4, 5, 6}, []int{3}, tensor.CPU, true)
		y := MatMul(a, b)
		defer y.ReleaseGraph()
		if len(y.Shape) != 0 || y.Data[0] != 32 {
			t.Fatalf("got shape=%v val=%v, want scalar 32", y.Shape, y.Data)
		}
		y.Backward()
		conv2dClose(t, "da", a.Grad, []float32{4, 5, 6}, 1e-6, 1e-6)
		conv2dClose(t, "db", b.Grad, []float32{1, 2, 3}, 1e-6, 1e-6)
	})
	t.Run("1d_3d", func(t *testing.T) {
		a := conv2dTestTensor(t, []float32{1, -2, 3}, []int{3}, tensor.CPU, true)
		b := conv2dTestTensor(t, []float32{
			1, 2, 3, 4, 5, 6,
			-1, 0, 2, 1, 3, -2,
		}, []int{2, 3, 2}, tensor.CPU, true)
		y := MatMul(a, b)
		defer y.ReleaseGraph()
		if len(y.Shape) != 2 || y.Shape[0] != 2 || y.Shape[1] != 2 {
			t.Fatalf("shape = %v, want [2 2]", y.Shape)
		}
		if err := GradCheck(func(in ...*Tensor) *Tensor {
			return SumAll(MatMul(in[0], in[1]))
		}, []*Tensor{a, b}, 1e-3, 2e-3, 2e-3); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("3d_1d", func(t *testing.T) {
		a := conv2dTestTensor(t, []float32{
			1, 2, 3, 4, 5, 6,
			-1, 0, 2, 1, 3, -2,
		}, []int{2, 2, 3}, tensor.CPU, true)
		b := conv2dTestTensor(t, []float32{0.5, -1, 2}, []int{3}, tensor.CPU, true)
		y := MatMul(a, b)
		defer y.ReleaseGraph()
		if len(y.Shape) != 2 || y.Shape[0] != 2 || y.Shape[1] != 2 {
			t.Fatalf("shape = %v, want [2 2]", y.Shape)
		}
		if err := GradCheck(func(in ...*Tensor) *Tensor {
			return SumAll(MatMul(in[0], in[1]))
		}, []*Tensor{a, b}, 1e-3, 2e-3, 2e-3); err != nil {
			t.Fatal(err)
		}
	})
}

func BenchmarkQuantizedComparison(b *testing.B) {
	const inF, outF = 1024, 1024
	rng := rand.New(rand.NewSource(11))
	lin, err := NewLinearLayer(inF, outF, tensor.CPU, rng)
	if err != nil {
		b.Fatal(err)
	}
	q8, err := lin.QuantizeInt8()
	if err != nil {
		b.Fatal(err)
	}
	q4, err := lin.QuantizeInt4(32)
	if err != nil {
		b.Fatal(err)
	}
	for _, rows := range []int{1, 16, 128} {
		xData := make([]float32, rows*inF)
		for i := range xData {
			xData[i] = float32(rng.NormFloat64()) * 0.5
		}
		x, err := New(xData, []int{rows, inF}, tensor.CPU, false)
		if err != nil {
			b.Fatal(err)
		}
		b.Run("F32/m"+itoaSmall(rows), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				var y *Tensor
				NoGrad(func() { y = lin.Forward(x) })
				y.ReleaseGraph()
			}
		})
		b.Run("Q8/m"+itoaSmall(rows), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				y := q8.Forward(x)
				y.ReleaseGraph()
			}
		})
		b.Run("Q4_g32/m"+itoaSmall(rows), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				y := q4.Forward(x)
				y.ReleaseGraph()
			}
		})
		x.Close()
	}
}

func itoaSmall(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}

func TestQuantizedLinear4CUDAParity(t *testing.T) {
	cases := []struct {
		name      string
		inF       int
		outF      int
		groupSize int
		withBias  bool
		shape     []int
	}{
		{"m1_g32_odd", 37, 23, 32, true, []int{1, 37}},
		{"m1_g16_128x19", 128, 19, 16, false, []int{1, 128}},
		{"m4_g16", 75, 29, 16, true, []int{4, 75}},
		{"m4_g64_1024x64", 1024, 64, 64, true, []int{4, 1024}},
		{"m5_g32", 64, 33, 32, true, []int{5, 64}},
		{"m32_g64_odd", 37, 19, 64, false, []int{32, 37}},
		{"m32_g32_1024x1024", 1024, 1024, 32, true, []int{32, 1024}},
		{"rank3_m1_g16", 64, 33, 16, false, []int{1, 1, 64}},
		{"rank3_m6_g32", 128, 64, 32, true, []int{2, 3, 128}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			quantizedCUDASetup(t)
			rng := rand.New(rand.NewSource(321))
			lin, err := NewLinearLayer(tc.inF, tc.outF, tensor.CPU, rng)
			if err != nil {
				t.Fatal(err)
			}
			var bias *Tensor
			if tc.withBias {
				bias = lin.Bias
			}
			qCPU, err := QuantizeGroupInt4(lin.Weight, bias, tc.groupSize)
			if err != nil {
				t.Fatal(err)
			}
			if qCPU.Device != tensor.CPU {
				t.Fatalf("CPU quantize4 device = %q, want CPU", qCPU.Device)
			}
			qCUDA, err := QuantizeGroupInt4(lin.Weight, bias, tc.groupSize)
			if err != nil {
				t.Fatal(err)
			}
			if err := qCUDA.ToCUDA(); err != nil {
				t.Fatal(err)
			}
			t.Cleanup(qCUDA.Close)
			if qCUDA.Device != tensor.CUDA || qCUDA.dataGPU == nil || qCUDA.scalesGPU == nil {
				t.Fatal("ToCUDA did not upload quantized int4 weights")
			}
			if tc.withBias != (qCUDA.biasGPU != nil) {
				t.Fatalf("bias GPU presence = %v, want %v", qCUDA.biasGPU != nil, tc.withBias)
			}

			rows := 1
			for _, d := range tc.shape[:len(tc.shape)-1] {
				rows *= d
			}
			xData := make([]float32, rows*tc.inF)
			for i := range xData {
				xData[i] = float32(rng.NormFloat64()) * 0.5
			}
			xCPU := conv2dTestTensor(t, xData, tc.shape, tensor.CPU, false)
			xCUDA := conv2dTestTensor(t, xData, tc.shape, tensor.CUDA, false)

			var yCPU, yCUDA *Tensor
			NoGrad(func() {
				yCPU = qCPU.Forward(xCPU)
				yCUDA = qCUDA.Forward(xCUDA)
			})
			t.Cleanup(func() { yCPU.ReleaseGraph() })
			t.Cleanup(func() { yCUDA.ReleaseGraph() })
			if yCUDA.Device != tensor.CUDA || yCUDA.Buffer() == nil || yCUDA.Data != nil {
				t.Fatal("CUDA forward did not return a device tensor")
			}
			if len(yCUDA.Shape) != len(yCPU.Shape) {
				t.Fatalf("shape = %v, want %v", yCUDA.Shape, yCPU.Shape)
			}
			for i := range yCPU.Shape {
				if yCUDA.Shape[i] != yCPU.Shape[i] {
					t.Fatalf("shape = %v, want %v", yCUDA.Shape, yCPU.Shape)
				}
			}
			got, err := yCUDA.ToHost()
			if err != nil {
				t.Fatal(err)
			}
			conv2dClose(t, tc.name, got, yCPU.Data, 2e-4, 2e-4)
		})
	}
}

func TestQuantizedLinear4CUDADeviceAndClose(t *testing.T) {
	quantizedCUDASetup(t)
	rng := rand.New(rand.NewSource(13))
	const inF, outF = 37, 23
	lin, err := NewLinearLayer(inF, outF, tensor.CPU, rng)
	if err != nil {
		t.Fatal(err)
	}
	wHost, err := lin.Weight.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	bHost, err := lin.Bias.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	wCUDA := conv2dTestTensor(t, wHost, lin.Weight.Shape, tensor.CUDA, false)
	bCUDA := conv2dTestTensor(t, bHost, lin.Bias.Shape, tensor.CUDA, false)

	qCPU, err := QuantizeGroupInt4(lin.Weight, lin.Bias, 32)
	if err != nil {
		t.Fatal(err)
	}
	qFromGPU, err := QuantizeGroupInt4(wCUDA, bCUDA, 32)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(qFromGPU.Close)
	if qFromGPU.Device != tensor.CUDA || qFromGPU.dataGPU == nil || qFromGPU.scalesGPU == nil || qFromGPU.biasGPU == nil {
		t.Fatal("QuantizeGroupInt4 on CUDA weights did not upload to CUDA")
	}
	qNoBiasGPU, err := QuantizeGroupInt4(wCUDA, nil, 16)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(qNoBiasGPU.Close)
	if qNoBiasGPU.Device != tensor.CUDA || qNoBiasGPU.biasGPU != nil {
		t.Fatal("CUDA int4 quantize without bias has unexpected state")
	}

	var xData [4 * inF]float32
	for i := range xData {
		xData[i] = float32(rng.NormFloat64()) * 0.5
	}
	xCPU := conv2dTestTensor(t, xData[:], []int{4, inF}, tensor.CPU, false)
	xCUDA := conv2dTestTensor(t, xData[:], []int{4, inF}, tensor.CUDA, false)

	qCopy, err := QuantizeGroupInt4(lin.Weight, lin.Bias, 32)
	if err != nil {
		t.Fatal(err)
	}
	if err := qCopy.ToCUDA(); err != nil {
		t.Fatal(err)
	}
	if err := qCopy.ToCUDA(); err != nil {
		t.Fatal(err)
	}
	qCopy.Close()
	qCopy.Close()
	if qCopy.Device != tensor.CPU || qCopy.dataGPU != nil || qCopy.scalesGPU != nil || qCopy.biasGPU != nil {
		t.Fatal("Close did not release CUDA buffers")
	}

	var yCPU, yGPU, yUploaded *Tensor
	NoGrad(func() {
		yCPU = qCPU.Forward(xCPU)
		yGPU = qFromGPU.Forward(xCUDA)
		yUploaded = qCopy.Forward(xCPU)
	})
	t.Cleanup(func() { yCPU.ReleaseGraph() })
	t.Cleanup(func() { yGPU.ReleaseGraph() })
	t.Cleanup(func() { yUploaded.ReleaseGraph() })
	conv2dClose(t, "cpu fallback after Close", yUploaded.Data, yCPU.Data, 1e-6, 1e-6)
	got, err := yGPU.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "quantize4 from CUDA weight", got, yCPU.Data, 2e-4, 2e-4)
}
