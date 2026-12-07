package autograd

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func TestHVPAndJVP(t *testing.T) {
	// f(x) = x0^3 + 2*x0*x1 + 3*x1^2 at x=[2, -1], v=[1, 2]
	// H(x) = [[6*x0, 2], [2, 6]] = [[12, 2], [2, 6]]
	// H(x)*v = [12*1 + 2*2, 2*1 + 6*2] = [16, 14]
	x, _ := New([]float32{2, -1}, []int{2}, tensor.CPU, false)
	v, _ := New([]float32{1, 2}, []int{2}, tensor.CPU, false)
	defer x.Close()
	defer v.Close()

	hvp, err := HVP(func(in *Tensor) *Tensor {
		x0 := Slice(in, 0, 0, 1)
		x1 := Slice(in, 0, 1, 2)
		return Add(Add(Mul(Mul(x0, x0), x0), MulScalar(Mul(x0, x1), 2)), MulScalar(Mul(x1, x1), 3))
	}, x, v, 1e-3)
	if err != nil {
		t.Fatal(err)
	}
	defer hvp.Close()
	wantHVP := []float32{16, 14}
	for i, w := range wantHVP {
		if math.Abs(float64(hvp.Data[i]-w)) > 2e-2 {
			t.Fatalf("HVP[%d]=%g want %g", i, hvp.Data[i], w)
		}
	}

	// g(x) = [x0^2, x0*x1], J(x) = [[4, 0], [-1, 2]], J(x)*v = [4, 3]
	y, jvp, err := JVP(func(in *Tensor) *Tensor {
		x0 := Slice(in, 0, 0, 1)
		x1 := Slice(in, 0, 1, 2)
		return Concat(0, Mul(x0, x0), Mul(x0, x1))
	}, x, v, 1e-3)
	if err != nil {
		t.Fatal(err)
	}
	defer y.Close()
	defer jvp.Close()
	wantJVP := []float32{4, 3}
	for i, w := range wantJVP {
		if math.Abs(float64(jvp.Data[i]-w)) > 2e-2 {
			t.Fatalf("JVP[%d]=%g want %g", i, jvp.Data[i], w)
		}
	}
}

func TestTrainingCheckpointWithExtras(t *testing.T) {
	w, _ := New([]float32{1, 2, 3, 4}, []int{2, 2}, tensor.CPU, true)
	defer w.Close()
	mod := &Module{Parameters: []Parameter{{Name: "w", Value: w}}}
	opt := NewAdamW(mod.NamedParameters(), 0.01, 0.0)
	ema, err := NewEMA(mod.NamedParameters(), 0.5)
	if err != nil {
		t.Fatal(err)
	}
	sched := NewCosineAnnealingLR(0.01, 0.001, 10, 2)

	// Run 2 steps so optimizer, EMA, and scheduler all have non-zero state.
	for step := 0; step < 2; step++ {
		opt.ZeroGrad()
		l := Sum(Mul(w, w), 0, 1)
		if err := l.Backward(); err != nil {
			t.Fatal(err)
		}
		opt.Step()
		sched.Step(opt)
		if err := ema.Update(); err != nil {
			t.Fatal(err)
		}
		l.ReleaseGraph()
	}
	wantW, _ := w.ToHost()
	wantEMA := ema.State()["w"]
	wantStep := sched.StepCount

	path := filepath.Join(t.TempDir(), "ckpt.safetensors")
	if err := SaveTrainingCheckpointWithExtras(path, mod, opt, nil, TrainingCheckpointExtras{EMA: ema, Scheduler: sched}, map[string]string{"epoch": "2"}); err != nil {
		t.Fatal(err)
	}

	// Reset into fresh model/opt/ema/sched and reload.
	w2, _ := New([]float32{0, 0, 0, 0}, []int{2, 2}, tensor.CPU, true)
	defer w2.Close()
	mod2 := &Module{Parameters: []Parameter{{Name: "w", Value: w2}}}
	opt2 := NewAdamW(mod2.NamedParameters(), 0.01, 0.0)
	ema2, _ := NewEMA(mod2.NamedParameters(), 0.5)
	sched2 := NewCosineAnnealingLR(0.01, 0.001, 10, 2)

	meta, err := LoadTrainingCheckpointWithExtras(path, mod2, opt2, nil, TrainingCheckpointExtras{EMA: ema2, Scheduler: sched2})
	if err != nil {
		t.Fatal(err)
	}
	if meta["epoch"] != "2" {
		t.Fatalf("meta epoch=%q want 2", meta["epoch"])
	}
	if sched2.StepCount != wantStep {
		t.Fatalf("sched2.StepCount=%d want %d", sched2.StepCount, wantStep)
	}
	gotW, _ := w2.ToHost()
	gotEMA := ema2.State()["w"]
	for i := range wantW {
		if math.Abs(float64(gotW[i]-wantW[i])) > 1e-6 {
			t.Fatalf("w[%d]=%g want %g", i, gotW[i], wantW[i])
		}
		if math.Abs(float64(gotEMA[i]-wantEMA[i])) > 1e-6 {
			t.Fatalf("ema[%d]=%g want %g", i, gotEMA[i], wantEMA[i])
		}
	}
}
