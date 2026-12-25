package autograd

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func TestAuditFixRMSpropPyTorchEpsOutsideSqrt(t *testing.T) {
	t.Run("standard", func(t *testing.T) {
		p := conv2dTestTensor(t, []float32{1.0}, []int{1}, tensor.CPU, true)
		o := NewRMSprop([]Parameter{{Name: "w", Value: p}}, RMSpropOptions{LR: 0.1, Alpha: 0.9, Eps: 1.0})
		defer o.Close()
		p.Grad = []float32{2.0}
		o.Step()
		// v = 0.1 * 4 = 0.4; denom = sqrt(0.4) + 1.0 (PyTorch formula)
		want := float32(1.0 - 0.1*2.0/(math.Sqrt(0.4)+1.0))
		if math.Abs(float64(p.Data[0]-want)) > 1e-6 {
			t.Fatalf("got %g want %g", p.Data[0], want)
		}
	})
	t.Run("centered", func(t *testing.T) {
		p := conv2dTestTensor(t, []float32{1.0}, []int{1}, tensor.CPU, true)
		o := NewRMSprop([]Parameter{{Name: "w", Value: p}}, RMSpropOptions{LR: 0.1, Alpha: 0.9, Eps: 1.0, Centered: true})
		defer o.Close()
		p.Grad = []float32{2.0}
		o.Step()
		// v = 0.4, g_avg = 0.2, v_centered = 0.4 - 0.04 = 0.36; denom = sqrt(0.36) + 1.0 = 1.6
		want := float32(1.0 - 0.1*2.0/(math.Sqrt(0.36)+1.0))
		if math.Abs(float64(p.Data[0]-want)) > 1e-6 {
			t.Fatalf("got %g want %g", p.Data[0], want)
		}
	})
}

func TestAuditFixTrainingCheckpointEMADecayAndSequentialLR(t *testing.T) {
	p1 := conv2dTestTensor(t, []float32{1, 2, 3, 4}, []int{4}, tensor.CPU, true)
	m1 := &Module{Parameters: []Parameter{{Name: "w", Value: p1}}}
	opt1 := NewAdamW(m1.NamedParameters(), 0.01, 0)
	defer opt1.Close()
	ema1, err := NewEMA(m1.NamedParameters(), 0.95)
	if err != nil {
		t.Fatal(err)
	}
	sched1 := NewSequentialLR([]LRScheduler{
		NewLinearLR(0.001, 0.01, 4),
		NewCosineAnnealingLR(0.01, 0.0001, 10, 0),
	}, []int{4})

	for range 5 {
		p1.Grad = []float32{0.1, -0.2, 0.3, -0.4}
		opt1.Step()
		sched1.Step(opt1)
		if err := ema1.Update(); err != nil {
			t.Fatal(err)
		}
	}

	path := filepath.Join(t.TempDir(), "ckpt.safetensors")
	if err := SaveTrainingCheckpointWithExtras(path, m1, opt1, nil, TrainingCheckpointExtras{
		EMA:       ema1,
		Scheduler: sched1,
	}, map[string]string{"epoch": "5"}); err != nil {
		t.Fatal(err)
	}

	p2 := conv2dTestTensor(t, []float32{0, 0, 0, 0}, []int{4}, tensor.CPU, true)
	m2 := &Module{Parameters: []Parameter{{Name: "w", Value: p2}}}
	opt2 := NewAdamW(m2.NamedParameters(), 0.01, 0)
	defer opt2.Close()
	ema2, err := NewEMA(m2.NamedParameters(), 0.5)
	if err != nil {
		t.Fatal(err)
	}
	sched2 := &SequentialLR{}

	meta, err := LoadTrainingCheckpointWithExtras(path, m2, opt2, nil, TrainingCheckpointExtras{
		EMA:       ema2,
		Scheduler: sched2,
	})
	if err != nil {
		t.Fatal(err)
	}
	if meta["epoch"] != "5" {
		t.Fatalf("meta epoch = %q", meta["epoch"])
	}
	if ema2.Decay != 0.95 {
		t.Fatalf("ema decay = %g, want 0.95", ema2.Decay)
	}
	if math.Abs(sched2.LR()-sched1.LR()) > 1e-12 {
		t.Fatalf("sched LR = %g, want %g", sched2.LR(), sched1.LR())
	}
	for range 3 {
		sched1.Step(opt1)
		sched2.Step(opt2)
		if math.Abs(sched2.LR()-sched1.LR()) > 1e-12 {
			t.Fatalf("stepped sched LR = %g, want %g", sched2.LR(), sched1.LR())
		}
	}

	// Failed load must not partially mutate EMA or Scheduler.
	badPath := filepath.Join(t.TempDir(), "bad.safetensors")
	if err := SaveTrainingCheckpointWithExtras(badPath, m1, opt1, nil, TrainingCheckpointExtras{
		EMA: ema1,
	}, nil); err != nil {
		t.Fatal(err)
	}
	origDecay := ema2.Decay
	origStep := sched2.StepCount
	if _, err := LoadTrainingCheckpointWithExtras(badPath, m2, opt2, nil, TrainingCheckpointExtras{
		EMA:       ema2,
		Scheduler: sched2,
	}); err == nil {
		t.Fatal("expected error when checkpoint is missing lr_scheduler")
	}
	if ema2.Decay != origDecay || sched2.StepCount != origStep {
		t.Fatalf("failed load mutated extras: decay=%g step=%d", ema2.Decay, sched2.StepCount)
	}
}

func TestAuditFixSGDValidateSnapshotRejectsRMSprop(t *testing.T) {
	p := conv2dTestTensor(t, []float32{1, 2}, []int{2}, tensor.CPU, true)
	opt, err := NewSGD([]Parameter{{Name: "w", Value: p}}, SGDOptions{LR: 0.01})
	if err != nil {
		t.Fatal(err)
	}
	defer opt.Close()
	snap, err := opt.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	snap.RMSprop = &RMSpropState{}
	if err := opt.ValidateSnapshot(snap); err == nil {
		t.Fatal("expected SGD.ValidateSnapshot to reject non-nil RMSprop state")
	}
}

func TestAuditFixClipGradValueValidation(t *testing.T) {
	p := conv2dTestTensor(t, []float32{1}, []int{1}, tensor.CPU, true)
	p.Grad = []float32{2}
	mustPanic := func(name string, fn func()) {
		t.Helper()
		t.Run(name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Fatal("expected panic")
				}
			}()
			fn()
		})
	}
	mustPanic("nan", func() { ClipGradValue([]Parameter{{Name: "w", Value: p}}, float32(math.NaN())) })
	mustPanic("inf", func() { ClipGradValue([]Parameter{{Name: "w", Value: p}}, float32(math.Inf(1))) })
	mustPanic("neg", func() { ClipGradValue([]Parameter{{Name: "w", Value: p}}, -1) })
	mustPanic("non_cpu", func() {
		ClipGradValue([]Parameter{{Name: "w", Value: &Tensor{Shape: []int{1}, Device: tensor.CUDA}}}, 1)
	})
}

func TestAuditFixModuleDictSetNil(t *testing.T) {
	d := NewModuleDict()
	d.Set("empty", nil)
	if d.Len() != 0 {
		t.Fatalf("len = %d, want 0", d.Len())
	}
	if len(d.Module().Children) != 0 {
		t.Fatalf("children = %d, want 0", len(d.Module().Children))
	}
}

func TestAuditFixKVCacheSelfAppend(t *testing.T) {
	k := conv2dTestTensor(t, []float32{1, 2, 3, 4}, []int{1, 1, 2, 2}, tensor.CPU, false)
	v := conv2dTestTensor(t, []float32{5, 6, 7, 8}, []int{1, 1, 2, 2}, tensor.CPU, false)
	var cache KVCache
	defer cache.Close()
	cache.Append(k, v)
	// Appending cache.K / cache.V forces a buffer reallocation while reading from old storage.
	ck, cv := cache.Append(cache.K, cache.V)
	if ck.Shape[2] != 4 || cv.Shape[2] != 4 {
		t.Fatalf("unexpected seq len: %v %v", ck.Shape, cv.Shape)
	}
	gotK, err := ck.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "K", gotK, []float32{1, 2, 3, 4, 1, 2, 3, 4}, 0, 0)
}

func TestAuditFixValidationPanics(t *testing.T) {
	x := conv2dTestTensor(t, []float32{1, 2, 3, 4}, []int{2, 2}, tensor.CPU, true)
	y := conv2dTestTensor(t, []float32{1, 2, 3, 4}, []int{2, 2}, tensor.CPU, false)
	x3 := conv2dTestTensor(t, []float32{1, 2, 3, 4}, []int{1, 1, 4}, tensor.CPU, false)
	mustPanic := func(name string, fn func()) {
		t.Helper()
		t.Run(name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Fatal("expected panic")
				}
			}()
			fn()
		})
	}
	nan64 := math.NaN()
	inf64 := math.Inf(1)
	nan32 := float32(nan64)
	inf32 := float32(inf64)

	mustPanic("cosine_nan_minlr", func() { NewCosineAnnealingLR(0.1, nan64, 10, 0) })
	mustPanic("cosine_inf_minlr", func() { NewCosineAnnealingLR(0.1, inf64, 10, 0) })
	mustPanic("step_inf_lr", func() { NewStepLR(inf64, 0.5, 2) })
	mustPanic("exp_inf_gamma", func() { NewExponentialLR(0.1, inf64) })
	mustPanic("linear_inf_end", func() { NewLinearLR(0.1, inf64, 5) })
	mustPanic("norm_nan_p", func() { Norm(x, nan32, 0, false) })
	mustPanic("norm_inf_p", func() { Norm(x, inf32, 0, false) })
	mustPanic("huber_inf_delta", func() { HuberLoss(x, y, inf32) })
	mustPanic("mse_bad_reduction", func() { MSELoss(x, y, LossOptions{Reduction: Reduction(99)}) })
	mustPanic("smooth_l1_bad_reduction", func() { SmoothL1Loss(x, y, LossOptions{Reduction: Reduction(99)}) })
	mustPanic("bce_bad_reduction", func() { BCEWithLogitsLoss(x, y, LossOptions{Reduction: Reduction(99)}) })
	mustPanic("instancenorm_nan_eps", func() { InstanceNorm(x3, nil, nil, nan32) })
	mustPanic("maxpool1d_bad_kernel", func() { MaxPool1d(x3, 0, 1, 0) })
	mustPanic("cumsum_bad_axis", func() { CumSum(Transpose(x, 0, 1), 5) })

	if _, err := NewLayerNormLayer(4, nan32, tensor.CPU); err == nil {
		t.Fatal("expected error for NaN eps in LayerNormLayer")
	}
	if _, err := NewRMSNormLayer(4, inf32, tensor.CPU); err == nil {
		t.Fatal("expected error for Inf eps in RMSNormLayer")
	}
	if _, err := NewGroupNormLayer(4, 2, inf32, tensor.CPU); err == nil {
		t.Fatal("expected error for Inf eps in GroupNormLayer")
	}
}
