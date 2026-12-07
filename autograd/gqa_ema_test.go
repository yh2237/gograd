package autograd

import (
	"math"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func TestRotaryHalfWithOffsetAndGQA(t *testing.T) {
	xData := make([]float32, 2*2*4*6)
	for i := range xData {
		xData[i] = float32((i%11)-5) * 0.2
	}
	x, err := New(xData, []int{2, 2, 4, 6}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(Mul(RotaryHalfWithOffset(in[0], 10000, 3), RotaryHalfWithOffset(in[0], 10000, 3)), 0, 1, 2, 3)
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("RotaryHalfWithOffset GradCheck: %v", err)
	}

	// Verify GQA + RoPE + KVCache incremental decode matches full causal forward.
	gqa, err := NewGroupedQueryAttention(16, 4, 2, tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	gqa.UseRoPE = true
	inData := make([]float32, 1*4*16)
	for i := range inData {
		inData[i] = float32((i%7)-3) * 0.15
	}
	fullIn, err := New(inData, []int{1, 4, 16}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer fullIn.Close()
	mask, err := CausalMask(4, tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	defer mask.Close()

	fullOut := gqa.Forward(fullIn, mask, nil)
	wantFull, err := fullOut.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	loss := Sum(fullOut, 0, 1, 2)
	if err := loss.Backward(); err != nil {
		t.Fatal(err)
	}
	if fullIn.Grad == nil {
		t.Fatal("missing GQA input grad")
	}
	loss.ReleaseGraph()

	cache := &KVCache{}
	defer cache.Close()
	var stepOuts []float32
	NoGrad(func() {
		for pos := 0; pos < 4; pos++ {
			tok, err := New(inData[pos*16:(pos+1)*16], []int{1, 1, 16}, tensor.CPU, false)
			if err != nil {
				t.Fatal(err)
			}
			out := gqa.Forward(tok, nil, cache)
			vals, err := out.ToHost()
			if err != nil {
				t.Fatal(err)
			}
			stepOuts = append(stepOuts, vals...)
			out.ReleaseGraph()
			tok.Close()
		}
	})
	if cache.SeqLen() != 4 {
		t.Fatalf("cache.SeqLen()=%d want 4", cache.SeqLen())
	}
	for i := range wantFull {
		if math.Abs(float64(stepOuts[i]-wantFull[i])) > 1e-4 {
			t.Fatalf("KVCache mismatch at %d: got %g want %g", i, stepOuts[i], wantFull[i])
		}
	}

	if !cuda.Available() {
		return
	}
	t.Run("cuda_rope_parity", func(t *testing.T) {
		ctx, err := NewCUDAContext()
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.Close()

		xc, _ := New(xData, []int{2, 2, 4, 6}, tensor.CPU, true)
		defer xc.Close()
		yc := RotaryHalfWithOffset(xc, 10000, 5)
		wantY, _ := yc.ToHost()
		lc := Sum(yc, 0, 1, 2, 3)
		_ = lc.Backward()
		wantG, _ := xc.GradToHost()
		lc.ReleaseGraph()

		xg, _ := New(xData, []int{2, 2, 4, 6}, tensor.CUDA, true)
		defer xg.Close()
		yg := RotaryHalfWithOffset(xg, 10000, 5)
		gotY, _ := yg.ToHost()
		lg := Sum(yg, 0, 1, 2, 3)
		if err := lg.Backward(); err != nil {
			t.Fatal(err)
		}
		gotG, _ := xg.GradToHost()
		lg.ReleaseGraph()

		for i := range wantY {
			if math.Abs(float64(gotY[i]-wantY[i])) > 1e-4 {
				t.Fatalf("cuda rope out[%d]=%g want %g", i, gotY[i], wantY[i])
			}
			if math.Abs(float64(gotG[i]-wantG[i])) > 1e-4 {
				t.Fatalf("cuda rope grad[%d]=%g want %g", i, gotG[i], wantG[i])
			}
		}
	})
}

func TestEMAAndSchedulersAndJacobian(t *testing.T) {
	w, err := New([]float32{1, 2, 3}, []int{3}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	params := []Parameter{{Name: "w", Value: w}}

	ema, err := NewEMA(params, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.CopyFrom([]float32{3, 4, 5}); err != nil {
		t.Fatal(err)
	}
	if err := ema.Update(); err != nil {
		t.Fatal(err)
	}
	restore, err := ema.Apply()
	if err != nil {
		t.Fatal(err)
	}
	gotEMA, _ := w.ToHost()
	for i, want := range []float32{2, 3, 4} {
		if math.Abs(float64(gotEMA[i]-want)) > 1e-6 {
			t.Fatalf("EMA[%d]=%g want %g", i, gotEMA[i], want)
		}
	}
	if err := restore(); err != nil {
		t.Fatal(err)
	}
	gotLive, _ := w.ToHost()
	for i, want := range []float32{3, 4, 5} {
		if math.Abs(float64(gotLive[i]-want)) > 1e-6 {
			t.Fatalf("restored[%d]=%g want %g", i, gotLive[i], want)
		}
	}
	st := ema.State()
	ema2, err := NewEMA(params, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	if err := ema2.LoadState(st); err != nil {
		t.Fatal(err)
	}

	opt := NewAdamW(params, 0.01, 0)
	lin := NewLinearLR(0.0, 0.01, 2)
	step := NewStepLR(0.01, 0.5, 2)
	seq := NewSequentialLR([]LRScheduler{lin, step}, []int{2})
	seq.Step(opt) // step 1 -> linear 0.005
	if math.Abs(seq.LR()-0.005) > 1e-7 {
		t.Fatalf("seq step 1 LR=%g want 0.005", seq.LR())
	}
	seq.Step(opt) // step 2 -> milestone -> stepLR step 1 -> 0.01
	if math.Abs(seq.LR()-0.01) > 1e-7 {
		t.Fatalf("seq step 2 LR=%g want 0.01", seq.LR())
	}
	seq.Step(opt) // step 3 -> stepLR step 2 -> 0.005
	if math.Abs(seq.LR()-0.005) > 1e-7 {
		t.Fatalf("seq step 3 LR=%g want 0.005", seq.LR())
	}

	// Jacobian of f(x) = [x0^2, x0*x1, x1^2] at [2, 3]:
	// [[4, 0], [3, 2], [0, 6]]
	jx, err := New([]float32{2, 3}, []int{2}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer jx.Close()
	jac, err := Jacobian(func(in *Tensor) *Tensor {
		x0 := Slice(in, 0, 0, 1)
		x1 := Slice(in, 0, 1, 2)
		return Concat(0, Mul(x0, x0), Mul(x0, x1), Mul(x1, x1))
	}, jx)
	if err != nil {
		t.Fatal(err)
	}
	defer jac.Close()
	wantJ := []float32{4, 0, 3, 2, 0, 6}
	for i, wv := range wantJ {
		if math.Abs(float64(jac.Data[i]-wv)) > 1e-5 {
			t.Fatalf("jac[%d]=%g want %g", i, jac.Data[i], wv)
		}
	}
}
