package autograd

import (
	"fmt"
	"math"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func causalPhaseData(n int, phase float64) []float32 {
	values := make([]float32, n)
	for i := range values {
		values[i] = float32(math.Sin(float64(i)*0.013+phase)*0.3) + float32(math.Cos(float64(i)*0.007+phase*0.5)*0.1)
	}
	return values
}

func causalMaskValues(nq, nk int) []float32 {
	values := make([]float32, nq*nk)
	offset := nk - nq
	for i := 0; i < nq; i++ {
		for j := i + offset + 1; j < nk; j++ {
			values[i*nk+j] = -1e9
		}
	}
	return values
}

func causalClose(t *testing.T, label string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length %d != %d", label, len(got), len(want))
	}
	var maxDiff float64
	maxIdx := 0
	for i := range got {
		d := math.Abs(float64(got[i] - want[i]))
		if d > maxDiff {
			maxDiff = d
			maxIdx = i
		}
	}
	if maxDiff > tol {
		t.Fatalf("%s mismatch at %d: got %g want %g (max diff %g > %g)", label, maxIdx, got[maxIdx], want[maxIdx], maxDiff, tol)
	}
}

func runCausalAttentionCase(t *testing.T, device tensor.Device, qShape, kShape, vShape, outShape []int, mode string, causalOp bool) [][]float32 {
	t.Helper()
	oldMode := AttentionAlgorithm
	AttentionAlgorithm = mode
	defer func() { AttentionAlgorithm = oldMode }()

	qData := causalPhaseData(numel(qShape), 0.1)
	kData := causalPhaseData(numel(kShape), 0.4)
	vData := causalPhaseData(numel(vShape), 0.7)
	upData := causalPhaseData(numel(outShape), 1.0)
	q, err := New(qData, qShape, device, true)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	k, err := New(kData, kShape, device, true)
	if err != nil {
		t.Fatal(err)
	}
	defer k.Close()
	v, err := New(vData, vShape, device, true)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	up, err := New(upData, outShape, device, false)
	if err != nil {
		t.Fatal(err)
	}
	defer up.Close()

	var y *Tensor
	if causalOp {
		y = ScaledDotProductAttentionCausal(q, k, v)
	} else {
		nq, nk := qShape[len(qShape)-2], kShape[len(kShape)-2]
		maskShape := []int{1, 1, nq, nk}
		mask, err := New(causalMaskValues(nq, nk), maskShape, device, false)
		if err != nil {
			t.Fatal(err)
		}
		defer mask.Close()
		y = ScaledDotProductAttention(q, k, v, mask)
	}
	out, err := y.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	if err := y.BackwardWithGrad(up); err != nil {
		t.Fatal(err)
	}
	qg, err := q.GradToHost()
	if err != nil {
		t.Fatal(err)
	}
	kg, err := k.GradToHost()
	if err != nil {
		t.Fatal(err)
	}
	vg, err := v.GradToHost()
	if err != nil {
		t.Fatal(err)
	}
	y.ReleaseGraph()
	y.Close()
	return [][]float32{out, qg, kg, vg}
}

func compareCausalAttention(t *testing.T, device tensor.Device, qShape, kShape, vShape, outShape []int, mode string, tol float64) {
	t.Helper()
	want := runCausalAttentionCase(t, device, qShape, kShape, vShape, outShape, "materialized", false)
	got := runCausalAttentionCase(t, device, qShape, kShape, vShape, outShape, mode, true)
	for i, label := range []string{"out", "dq", "dk", "dv"} {
		causalClose(t, label, got[i], want[i], tol)
	}
}

func TestCausalAttentionCPU(t *testing.T) {
	for _, seq := range []int{17, 64, 130} {
		for _, depth := range []int{32, 64, 128} {
			for _, mode := range []string{"materialized", "flash"} {
				name := fmt.Sprintf("seq%d_d%d_%s", seq, depth, mode)
				t.Run(name, func(t *testing.T) {
					shape := []int{1, 2, seq, depth}
					compareCausalAttention(t, tensor.CPU, shape, shape, shape, shape, mode, 1e-3)
				})
			}
		}
	}
}

func TestCausalAttentionCPUDecode(t *testing.T) {
	for _, tc := range []struct{ nq, nk int }{{1, 32}, {4, 32}, {4, 130}} {
		for _, mode := range []string{"materialized", "flash"} {
			name := fmt.Sprintf("nq%d_nk%d_%s", tc.nq, tc.nk, mode)
			t.Run(name, func(t *testing.T) {
				qShape := []int{1, 2, tc.nq, 64}
				kShape := []int{1, 2, tc.nk, 64}
				vShape := []int{1, 2, tc.nk, 48}
				outShape := []int{1, 2, tc.nq, 48}
				compareCausalAttention(t, tensor.CPU, qShape, kShape, vShape, outShape, mode, 1e-3)
			})
		}
	}
}

func TestCausalAttentionCUDA(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Skip(err)
	}
	defer ctx.Close()
	for _, seq := range []int{17, 64, 256} {
		for _, depth := range []int{32, 64, 128} {
			for _, mode := range []string{"materialized", "flash"} {
				name := fmt.Sprintf("seq%d_d%d_%s", seq, depth, mode)
				t.Run(name, func(t *testing.T) {
					shape := []int{1, 2, seq, depth}
					compareCausalAttention(t, tensor.CUDA, shape, shape, shape, shape, mode, 5e-3)
				})
			}
		}
	}
}

func TestCausalAttentionCUDADecode(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Skip(err)
	}
	defer ctx.Close()
	for _, tc := range []struct{ nq, nk int }{{1, 32}, {4, 32}, {4, 130}} {
		for _, mode := range []string{"materialized", "flash"} {
			name := fmt.Sprintf("nq%d_nk%d_%s", tc.nq, tc.nk, mode)
			t.Run(name, func(t *testing.T) {
				qShape := []int{1, 2, tc.nq, 64}
				kShape := []int{1, 2, tc.nk, 64}
				vShape := []int{1, 2, tc.nk, 48}
				outShape := []int{1, 2, tc.nq, 48}
				compareCausalAttention(t, tensor.CUDA, qShape, kShape, vShape, outShape, mode, 5e-3)
			})
		}
	}
}

func benchmarkCausalAttention(b *testing.B, device tensor.Device, batch, heads, seq, depth int, causal bool) {
	shape := []int{batch, heads, seq, depth}
	qData := causalPhaseData(numel(shape), 0.1)
	kData := causalPhaseData(numel(shape), 0.4)
	vData := causalPhaseData(numel(shape), 0.7)
	q, err := New(qData, shape, device, false)
	if err != nil {
		b.Fatal(err)
	}
	defer q.Close()
	k, err := New(kData, shape, device, false)
	if err != nil {
		b.Fatal(err)
	}
	defer k.Close()
	v, err := New(vData, shape, device, false)
	if err != nil {
		b.Fatal(err)
	}
	defer v.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		var y *Tensor
		if causal {
			y = ScaledDotProductAttentionCausal(q, k, v)
		} else {
			y = ScaledDotProductAttention(q, k, v, nil)
		}
		y.ReleaseGraph()
	}
}

func BenchmarkCausalAttention(b *testing.B) {
	oldMode := AttentionAlgorithm
	AttentionAlgorithm = "flash"
	defer func() { AttentionAlgorithm = oldMode }()

	for _, causal := range []bool{false, true} {
		label := "full"
		if causal {
			label = "causal"
		}
		b.Run("CPU/flash_seq512_"+label, func(b *testing.B) {
			benchmarkCausalAttention(b, tensor.CPU, 1, 4, 512, 64, causal)
		})
	}
	if !cuda.Available() {
		b.Skip("CUDA unavailable")
	}
	for _, causal := range []bool{false, true} {
		label := "full"
		if causal {
			label = "causal"
		}
		b.Run("CUDA/flash_seq1024_"+label, func(b *testing.B) {
			ctx, err := NewCUDAContext()
			if err != nil {
				b.Skip(err)
			}
			defer ctx.Close()
			benchmarkCausalAttention(b, tensor.CUDA, 2, 4, 1024, 64, causal)
		})
	}
}
