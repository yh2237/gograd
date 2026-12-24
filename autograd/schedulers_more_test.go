package autograd

import (
	"encoding/json"
	"math"
	"testing"
)

func newSchedulerTestOptimizer(t *testing.T, lr float32) *AdamW {
	t.Helper()
	p := Must([]float32{1, 2}, []int{2}, true)
	t.Cleanup(p.Close)
	return NewAdamW([]Parameter{{Name: "p", Value: p}}, lr, 0)
}

func expectSchedulerPanic(t *testing.T, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	fn()
}

func TestMultiStepLR(t *testing.T) {
	opt := newSchedulerTestOptimizer(t, 1)
	sched := NewMultiStepLR(0.1, []int{2, 5}, 0.1)
	var _ LRScheduler = sched

	if math.Abs(float64(sched.LR())-0.1) > 1e-6 {
		t.Fatalf("initial LR = %v, want 0.1", sched.LR())
	}
	want := []float64{0.1, 0.1, 0.01, 0.01, 0.01, 0.001, 0.001}
	for step, w := range want {
		if step > 0 {
			sched.Step(opt)
		}
		if math.Abs(sched.LR()-w) > 1e-6 {
			t.Fatalf("step %d LR = %v, want %v", step, sched.LR(), w)
		}
		if step > 0 && math.Abs(float64(opt.LearningRate())-w) > 1e-6 {
			t.Fatalf("step %d optimizer LR = %v, want %v", step, opt.LearningRate(), w)
		}
	}

	data, err := json.Marshal(sched)
	if err != nil {
		t.Fatal(err)
	}
	var restored MultiStepLR
	if err := json.Unmarshal(data, &restored); err != nil {
		t.Fatal(err)
	}
	if restored.StepCount != sched.StepCount || restored.BaseLR != sched.BaseLR || restored.Gamma != sched.Gamma || len(restored.Milestones) != 2 {
		t.Fatalf("unexpected restored scheduler: %+v", restored)
	}
	if math.Abs(restored.LR()-sched.LR()) > 1e-6 {
		t.Fatalf("restored LR = %v, want %v", restored.LR(), sched.LR())
	}
}

func TestMultiStepLRValidation(t *testing.T) {
	expectSchedulerPanic(t, func() { NewMultiStepLR(0, []int{1}, 0.5) })
	expectSchedulerPanic(t, func() { NewMultiStepLR(0.1, []int{1}, 0) })
	expectSchedulerPanic(t, func() { NewMultiStepLR(0.1, []int{0}, 0.5) })
	expectSchedulerPanic(t, func() { NewMultiStepLR(0.1, []int{3, 3}, 0.5) })
	expectSchedulerPanic(t, func() { NewMultiStepLR(0.1, []int{4, 2}, 0.5) })
}

func TestReduceLROnPlateauMin(t *testing.T) {
	opt := newSchedulerTestOptimizer(t, 1)
	sched := NewReduceLROnPlateau(0.1, ReduceLROnPlateauOptions{
		Mode:      "min",
		Factor:    0.5,
		Patience:  1,
		Threshold: 0.01,
		MinLR:     0.01,
	})
	if math.Abs(float64(sched.LR())-0.1) > 1e-6 {
		t.Fatalf("initial LR = %v, want 0.1", sched.LR())
	}
	steps := []struct {
		metric float32
		want   float32
	}{
		{1.0, 0.1},
		{1.0, 0.1},
		{1.0, 0.05},
		{0.5, 0.05},
		{0.5, 0.05},
		{0.5, 0.025},
		{0.5, 0.025},
		{0.5, 0.0125},
		{0.5, 0.0125},
		{0.5, 0.01},
		{0.5, 0.01},
		{0.5, 0.01},
	}
	for i, tc := range steps {
		got := sched.StepMetric(tc.metric, opt)
		if math.Abs(float64(got-tc.want)) > 1e-6 {
			t.Fatalf("step %d LR = %v, want %v", i, got, tc.want)
		}
		if math.Abs(float64(sched.LR())-float64(tc.want)) > 1e-6 {
			t.Fatalf("step %d scheduler LR = %v, want %v", i, sched.LR(), tc.want)
		}
		if math.Abs(float64(opt.LearningRate())-float64(tc.want)) > 1e-6 {
			t.Fatalf("step %d optimizer LR = %v, want %v", i, opt.LearningRate(), tc.want)
		}
	}
}

func TestReduceLROnPlateauMaxAndDefaults(t *testing.T) {
	opt := newSchedulerTestOptimizer(t, 1)
	sched := NewReduceLROnPlateau(0.2, ReduceLROnPlateauOptions{
		Mode:     "max",
		Factor:   0.5,
		Patience: 0,
		MinLR:    0.05,
	})
	for _, metric := range []float32{1.0, 2.0, 2.0, 2.0} {
		sched.StepMetric(metric, opt)
	}
	if math.Abs(float64(sched.LR())-0.05) > 1e-6 {
		t.Fatalf("max mode LR = %v, want 0.05", sched.LR())
	}

	defaults := NewReduceLROnPlateau(0.1, ReduceLROnPlateauOptions{})
	if defaults.Mode != "min" || defaults.Factor != 0.1 || defaults.LR() != 0.1 {
		t.Fatalf("unexpected defaults: %+v", defaults)
	}
}

func TestReduceLROnPlateauValidation(t *testing.T) {
	expectSchedulerPanic(t, func() { NewReduceLROnPlateau(0, ReduceLROnPlateauOptions{}) })
	expectSchedulerPanic(t, func() {
		NewReduceLROnPlateau(0.1, ReduceLROnPlateauOptions{Mode: "avg"})
	})
	expectSchedulerPanic(t, func() {
		NewReduceLROnPlateau(0.1, ReduceLROnPlateauOptions{Factor: 1.5})
	})
	expectSchedulerPanic(t, func() {
		NewReduceLROnPlateau(0.1, ReduceLROnPlateauOptions{Patience: -1})
	})
	expectSchedulerPanic(t, func() {
		NewReduceLROnPlateau(0.1, ReduceLROnPlateauOptions{Threshold: -1})
	})
	expectSchedulerPanic(t, func() {
		NewReduceLROnPlateau(0.1, ReduceLROnPlateauOptions{MinLR: -1})
	})
}
