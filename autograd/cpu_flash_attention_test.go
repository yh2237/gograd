package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func cpuFlashRand(rng *rand.Rand, n int, scale float64) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64()) * float32(scale)
	}
	return v
}

func cpuFlashTestTensor(t *testing.T, data []float32, shape []int, grad bool) *Tensor {
	t.Helper()
	x, err := New(data, shape, tensor.CPU, grad)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(x.Close)
	return x
}

func cpuFlashCloseValues(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length %d != %d", name, len(got), len(want))
	}
	var maxDiff float64
	var maxIdx int
	for i := range got {
		d := math.Abs(float64(got[i] - want[i]))
		if d > maxDiff {
			maxDiff, maxIdx = d, i
		}
	}
	if maxDiff > tol {
		t.Fatalf("%s mismatch at %d: got %g want %g (max diff %g > %g)", name, maxIdx, got[maxIdx], want[maxIdx], maxDiff, tol)
	}
}

func cpuFlashRunAttention(t *testing.T, qd, kd, vd, upData []float32, qShape, kShape, vShape, outShape []int, newMask func() *Tensor, scale float32, tiled bool) (out, qg, kg, vg []float32) {
	t.Helper()
	q := cpuFlashTestTensor(t, qd, qShape, true)
	k := cpuFlashTestTensor(t, kd, kShape, true)
	v := cpuFlashTestTensor(t, vd, vShape, true)
	up := cpuFlashTestTensor(t, upData, outShape, false)
	mask := newMask()
	var y *Tensor
	if tiled {
		y = cpuTiledAttention(q, k, v, mask, scale)
	} else {
		y = ScaledDotProductAttention(q, k, v, mask)
	}
	var err error
	out, err = y.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	if err = y.BackwardWithGrad(up); err != nil {
		t.Fatal(err)
	}
	qg, err = q.GradToHost()
	if err != nil {
		t.Fatal(err)
	}
	kg, err = k.GradToHost()
	if err != nil {
		t.Fatal(err)
	}
	vg, err = v.GradToHost()
	if err != nil {
		t.Fatal(err)
	}
	y.ReleaseGraph()
	return out, qg, kg, vg
}

func TestCPUTiledAttentionParity(t *testing.T) {
	cases := []struct {
		name          string
		batch, heads  int
		qSeq, kvSeq   int
		depth, valDim int
		mask          string
		maskShape     []int
	}{
		{"no_mask", 2, 3, 5, 7, 8, 6, "none", nil},
		{"causal", 2, 2, 37, 37, 13, 11, "causal", []int{1, 1, 37, 37}},
		{"non_square_broadcast", 1, 2, 40, 73, 16, 12, "random", []int{1, 1, 40, 73}},
		{"tail_head_dim", 2, 1, 9, 11, 5, 3, "none", nil},
		{"qseq_not_multiple", 1, 2, 37, 45, 10, 9, "random", []int{1, 1, 1, 45}},
		{"long_query", 2, 1, 70, 19, 7, 5, "none", nil},
	}
	for ci, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(int64(100 + ci)))
			qd := cpuFlashRand(rng, tc.batch*tc.heads*tc.qSeq*tc.depth, .4)
			kd := cpuFlashRand(rng, tc.batch*tc.heads*tc.kvSeq*tc.depth, .4)
			vd := cpuFlashRand(rng, tc.batch*tc.heads*tc.kvSeq*tc.valDim, .4)
			up := cpuFlashRand(rng, tc.batch*tc.heads*tc.qSeq*tc.valDim, .5)
			var maskData []float32
			if tc.mask != "none" && tc.mask != "causal" {
				maskData = cpuFlashRand(rng, numel(tc.maskShape), .2)
			}
			newMask := func() *Tensor {
				switch tc.mask {
				case "none":
					return nil
				case "causal":
					m, err := CausalMask(tc.qSeq, tensor.CPU)
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(m.Close)
					return m
				default:
					return cpuFlashTestTensor(t, append([]float32(nil), maskData...), tc.maskShape, false)
				}
			}
			qShape := []int{tc.batch, tc.heads, tc.qSeq, tc.depth}
			kShape := []int{tc.batch, tc.heads, tc.kvSeq, tc.depth}
			vShape := []int{tc.batch, tc.heads, tc.kvSeq, tc.valDim}
			outShape := []int{tc.batch, tc.heads, tc.qSeq, tc.valDim}
			scale := 1 / float32(math.Sqrt(float64(tc.depth)))
			wantOut, wantQ, wantK, wantV := cpuFlashRunAttention(t, qd, kd, vd, up, qShape, kShape, vShape, outShape, newMask, scale, false)
			gotOut, gotQ, gotK, gotV := cpuFlashRunAttention(t, qd, kd, vd, up, qShape, kShape, vShape, outShape, newMask, scale, true)
			const tol = 2e-4
			cpuFlashCloseValues(t, "out", gotOut, wantOut, tol)
			cpuFlashCloseValues(t, "dq", gotQ, wantQ, tol)
			cpuFlashCloseValues(t, "dk", gotK, wantK, tol)
			cpuFlashCloseValues(t, "dv", gotV, wantV, tol)
		})
	}
}

func TestCPUTiledAttentionScalarFallback(t *testing.T) {
	prev := useCPUAVX2
	useCPUAVX2 = false
	defer func() { useCPUAVX2 = prev }()
	rng := rand.New(rand.NewSource(7))
	qd := cpuFlashRand(rng, 2*1*11*9, .4)
	kd := cpuFlashRand(rng, 2*1*13*9, .4)
	vd := cpuFlashRand(rng, 2*1*13*6, .4)
	up := cpuFlashRand(rng, 2*1*11*6, .5)
	qShape := []int{2, 1, 11, 9}
	kShape := []int{2, 1, 13, 9}
	vShape := []int{2, 1, 13, 6}
	outShape := []int{2, 1, 11, 6}
	scale := 1 / float32(math.Sqrt(9))
	noMask := func() *Tensor { return nil }
	wantOut, wantQ, wantK, wantV := cpuFlashRunAttention(t, qd, kd, vd, up, qShape, kShape, vShape, outShape, noMask, scale, false)
	gotOut, gotQ, gotK, gotV := cpuFlashRunAttention(t, qd, kd, vd, up, qShape, kShape, vShape, outShape, noMask, scale, true)
	const tol = 2e-4
	cpuFlashCloseValues(t, "out", gotOut, wantOut, tol)
	cpuFlashCloseValues(t, "dq", gotQ, wantQ, tol)
	cpuFlashCloseValues(t, "dk", gotK, wantK, tol)
	cpuFlashCloseValues(t, "dv", gotV, wantV, tol)
}

func TestCPUFlashAttentionPackedReuse(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	shape := []int{1, 2, 9, 16}
	valShape := []int{1, 2, 9, 16}
	q := cpuFlashTestTensor(t, cpuFlashRand(rng, numel(shape), .4), shape, true)
	k := cpuFlashTestTensor(t, cpuFlashRand(rng, numel(shape), .4), shape, true)
	v := cpuFlashTestTensor(t, cpuFlashRand(rng, numel(valShape), .4), valShape, true)
	up := cpuFlashTestTensor(t, cpuFlashRand(rng, numel(valShape), .5), valShape, false)
	scale := 1 / float32(math.Sqrt(16))
	y := cpuTiledAttention(q, k, v, nil, scale)
	if err := y.BackwardWithGradOptions(up, BackwardOptions{RetainGraph: true}); err != nil {
		t.Fatal(err)
	}
	firstQ, _ := q.GradToHost()
	q.ZeroGrad()
	k.ZeroGrad()
	v.ZeroGrad()
	if err := y.BackwardWithGrad(up); err != nil {
		t.Fatal(err)
	}
	secondQ, _ := q.GradToHost()
	cpuFlashCloseValues(t, "repeated dq", secondQ, firstQ, 1e-6)
	if y.backward != nil {
		t.Fatalf("backward did not release saved packed tiles")
	}

	y2 := cpuTiledAttention(q, k, v, nil, scale)
	y2.ReleaseGraph()
	if !y2.disposed.Load() || y2.backward != nil {
		t.Fatalf("ReleaseGraph did not release saved packed tiles")
	}
}

func benchmarkCPUAttention(b *testing.B, seq int, tiled, backward bool) {
	const batch, heads, depth, valDim = 1, 1, 64, 64
	shape := []int{batch, heads, seq, depth}
	outShape := []int{batch, heads, seq, valDim}
	data := func(phase float64) []float32 {
		x := make([]float32, numel(shape))
		for i := range x {
			x[i] = float32(math.Sin(float64(i)*.013+phase)) * .3
		}
		return x
	}
	q, err := New(data(.1), shape, tensor.CPU, true)
	if err != nil {
		b.Fatal(err)
	}
	k, err := New(data(.4), shape, tensor.CPU, true)
	if err != nil {
		b.Fatal(err)
	}
	v, err := New(data(.7), outShape, tensor.CPU, true)
	if err != nil {
		b.Fatal(err)
	}
	upData := make([]float32, numel(outShape))
	for i := range upData {
		upData[i] = float32(math.Cos(float64(i)*.017)) * .5
	}
	up, err := New(upData, outShape, tensor.CPU, false)
	if err != nil {
		b.Fatal(err)
	}
	defer q.Close()
	defer k.Close()
	defer v.Close()
	defer up.Close()
	scale := 1 / float32(math.Sqrt(depth))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		var y *Tensor
		if tiled {
			y = cpuTiledAttention(q, k, v, nil, scale)
		} else {
			y = ScaledDotProductAttention(q, k, v, nil)
		}
		if backward {
			if err := y.BackwardWithGrad(up); err != nil {
				b.Fatal(err)
			}
			q.ZeroGrad()
			k.ZeroGrad()
			v.ZeroGrad()
		}
		y.ReleaseGraph()
	}
}

func runCPUAttentionBenchmarks(b *testing.B, tiled bool) {
	for _, seq := range []int{512, 1024} {
		b.Run(fmt.Sprintf("seq%d/forward", seq), func(b *testing.B) {
			benchmarkCPUAttention(b, seq, tiled, false)
		})
		b.Run(fmt.Sprintf("seq%d/backward", seq), func(b *testing.B) {
			benchmarkCPUAttention(b, seq, tiled, true)
		})
	}
}

func BenchmarkCPUTiledAttention(b *testing.B) {
	runCPUAttentionBenchmarks(b, true)
}

func BenchmarkCPUMaterializedAttention(b *testing.B) {
	runCPUAttentionBenchmarks(b, false)
}

func BenchmarkCPUFlashAttention(b *testing.B) {
	b.Run("seq512/forward", func(b *testing.B) {
		benchmarkCPUAttention(b, 512, true, false)
	})
	b.Run("seq512/backward", func(b *testing.B) {
		benchmarkCPUAttention(b, 512, true, true)
	})
}
