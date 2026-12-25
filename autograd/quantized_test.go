package autograd

import (
	"math"
	"math/rand"
	"runtime"
	"slices"
	"testing"

	"github.com/yh2237/gograd/cuda"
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

func quantizedCUDASetup(t *testing.T) {
	t.Helper()
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(ctx.Close)
	before := cuda.MemoryStats().LiveBytes
	t.Cleanup(func() {
		if after := cuda.MemoryStats().LiveBytes; after != before {
			t.Errorf("quantized CUDA live bytes changed: %d -> %d", before, after)
		}
	})
}

func TestQuantizedLinearCUDAParity(t *testing.T) {
	cases := []struct {
		name     string
		inF      int
		outF     int
		withBias bool
		shape    []int
	}{
		{"m1_odd", 37, 19, true, []int{1, 37}},
		{"m1_128x64_nobias", 128, 64, false, []int{1, 128}},
		{"m4_1024x64", 1024, 64, true, []int{4, 1024}},
		{"m5_64x64", 64, 64, true, []int{5, 64}},
		{"m32_odd", 37, 19, false, []int{32, 37}},
		{"m32_1024x1024", 1024, 1024, true, []int{32, 1024}},
		{"rank3_m1", 128, 64, true, []int{1, 1, 128}},
		{"rank3_m6", 37, 23, true, []int{2, 3, 37}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			quantizedCUDASetup(t)
			rng := rand.New(rand.NewSource(123))
			lin, err := NewLinearLayer(tc.inF, tc.outF, tensor.CPU, rng)
			if err != nil {
				t.Fatal(err)
			}
			var bias *Tensor
			if tc.withBias {
				bias = lin.Bias
			}
			qCPU, err := QuantizeRowInt8(lin.Weight, bias)
			if err != nil {
				t.Fatal(err)
			}
			if qCPU.Device != tensor.CPU {
				t.Fatalf("CPU quantize device = %q, want CPU", qCPU.Device)
			}
			qCUDA, err := QuantizeRowInt8(lin.Weight, bias)
			if err != nil {
				t.Fatal(err)
			}
			if err := qCUDA.ToCUDA(); err != nil {
				t.Fatal(err)
			}
			t.Cleanup(qCUDA.Close)
			if qCUDA.Device != tensor.CUDA || qCUDA.dataGPU == nil || qCUDA.scalesGPU == nil {
				t.Fatal("ToCUDA did not upload quantized weights")
			}
			if tc.withBias != (qCUDA.biasGPU != nil) {
				t.Fatalf("bias GPU presence = %v, want %v", qCUDA.biasGPU != nil, tc.withBias)
			}

			xData := make([]float32, numel(tc.shape))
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
			if !slices.Equal(yCUDA.Shape, yCPU.Shape) {
				t.Fatalf("shape = %v, want %v", yCUDA.Shape, yCPU.Shape)
			}
			got, err := yCUDA.ToHost()
			if err != nil {
				t.Fatal(err)
			}
			conv2dClose(t, tc.name, got, yCPU.Data, 2e-4, 2e-4)
		})
	}
}

func TestQuantizedLinearCUDADeviceAndClose(t *testing.T) {
	quantizedCUDASetup(t)
	rng := rand.New(rand.NewSource(7))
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

	qCPU, err := QuantizeRowInt8(lin.Weight, lin.Bias)
	if err != nil {
		t.Fatal(err)
	}
	qFromGPU, err := QuantizeRowInt8(wCUDA, bCUDA)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(qFromGPU.Close)
	if qFromGPU.Device != tensor.CUDA || qFromGPU.dataGPU == nil || qFromGPU.scalesGPU == nil || qFromGPU.biasGPU == nil {
		t.Fatal("QuantizeRowInt8 on CUDA weights did not upload to CUDA")
	}
	qNoBias, err := QuantizeRowInt8(wCUDA, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(qNoBias.Close)
	if qNoBias.Device != tensor.CUDA || qNoBias.biasGPU != nil {
		t.Fatal("CUDA quantize without bias has unexpected state")
	}

	var xData [4 * inF]float32
	for i := range xData {
		xData[i] = float32(rng.NormFloat64()) * 0.5
	}
	xCPU := conv2dTestTensor(t, xData[:], []int{4, inF}, tensor.CPU, false)
	xCUDA := conv2dTestTensor(t, xData[:], []int{4, inF}, tensor.CUDA, false)

	qCopy, err := QuantizeRowInt8(lin.Weight, lin.Bias)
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
	conv2dClose(t, "quantize from CUDA weight", got, yCPU.Data, 2e-4, 2e-4)
}

func benchmarkQuantizedLinearCUDACase(b *testing.B, int4 bool, rows int) {
	if !cuda.Available() {
		b.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		b.Fatal(err)
	}
	defer ctx.Close()
	const inF, outF = 1024, 1024
	rng := rand.New(rand.NewSource(11))
	lin, err := NewLinearLayer(inF, outF, tensor.CPU, rng)
	if err != nil {
		b.Fatal(err)
	}
	var forward func(*Tensor) *Tensor
	if int4 {
		q, err := lin.QuantizeInt4(32)
		if err != nil {
			b.Fatal(err)
		}
		if err := q.ToCUDA(); err != nil {
			b.Fatal(err)
		}
		defer q.Close()
		forward = q.Forward
	} else {
		q, err := lin.QuantizeInt8()
		if err != nil {
			b.Fatal(err)
		}
		if err := q.ToCUDA(); err != nil {
			b.Fatal(err)
		}
		defer q.Close()
		forward = q.Forward
	}
	xData := make([]float32, rows*inF)
	for i := range xData {
		xData[i] = float32(rng.NormFloat64()) * 0.5
	}
	x, err := New(xData, []int{rows, inF}, tensor.CUDA, false)
	if err != nil {
		b.Fatal(err)
	}
	defer x.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		y := forward(x)
		y.ReleaseGraph()
	}
}

func BenchmarkQuantizedLinearCUDA(b *testing.B) {
	for _, rows := range []int{1, 16} {
		b.Run("Q8/m"+itoaSmall(rows), func(b *testing.B) {
			benchmarkQuantizedLinearCUDACase(b, false, rows)
		})
		b.Run("Q4_g32/m"+itoaSmall(rows), func(b *testing.B) {
			benchmarkQuantizedLinearCUDACase(b, true, rows)
		})
	}
}
