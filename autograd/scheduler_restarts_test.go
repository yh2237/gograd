package autograd

import (
	"encoding/json"
	"math"
	"testing"
)

func warmRestartReferenceLR(baseLR, minLR float64, t0, tMult, steps int) float64 {
	tcur, ti := 0, t0
	for i := 0; i < steps; i++ {
		tcur++
		if tcur >= ti {
			tcur %= ti
			ti *= tMult
		}
	}
	return minLR + 0.5*(baseLR-minLR)*(1+math.Cos(math.Pi*float64(tcur)/float64(ti)))
}

func TestCosineAnnealingWarmRestarts(t *testing.T) {
	cases := []struct {
		name  string
		t0    int
		tMult int
	}{
		{"constant_cycles", 4, 1},
		{"growing_cycles", 3, 2},
		{"unit_cycle", 1, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opt := newSchedulerTestOptimizer(t, 1)
			sched := NewCosineAnnealingWarmRestarts(0.1, 0.01, tc.t0, tc.tMult)
			var _ LRScheduler = sched
			for step := 0; step <= 40; step++ {
				if step > 0 {
					sched.Step(opt)
				}
				want := warmRestartReferenceLR(0.1, 0.01, tc.t0, tc.tMult, step)
				if math.Abs(sched.LR()-want) > 1e-9 {
					t.Fatalf("step %d LR = %.12g, want %.12g", step, sched.LR(), want)
				}
				if math.Abs(float64(opt.LearningRate())-want) > 1e-6 && step > 0 {
					t.Fatalf("step %d optimizer LR = %.12g, want %.12g", step, opt.LearningRate(), want)
				}
			}
		})
	}
}

func TestCosineAnnealingWarmRestartsBoundariesAndDefaultTMult(t *testing.T) {
	opt := newSchedulerTestOptimizer(t, 1)
	sched := NewCosineAnnealingWarmRestarts(0.1, 0, 10, 0)
	if sched.TMult != 1 {
		t.Fatalf("default TMult = %d, want 1", sched.TMult)
	}
	if math.Abs(sched.LR()-0.1) > 1e-9 {
		t.Fatalf("initial LR = %v, want 0.1", sched.LR())
	}
	for i := 0; i < 10; i++ {
		sched.Step(opt)
	}
	if math.Abs(sched.LR()-0.1) > 1e-9 {
		t.Fatalf("LR after T0 steps = %v, want restart to 0.1", sched.LR())
	}

	growing := NewCosineAnnealingWarmRestarts(0.1, 0, 10, 2)
	for i := 0; i < 10; i++ {
		growing.Step(opt)
	}
	if math.Abs(growing.LR()-0.1) > 1e-9 {
		t.Fatalf("growing LR at restart = %v, want 0.1", growing.LR())
	}
	for i := 0; i < 20; i++ {
		growing.Step(opt)
	}
	if math.Abs(growing.LR()-0.1) > 1e-9 {
		t.Fatalf("growing LR at second restart = %v, want 0.1", growing.LR())
	}
}

func TestCosineAnnealingWarmRestartsJSON(t *testing.T) {
	sched := NewCosineAnnealingWarmRestarts(0.2, 0.02, 5, 2)
	opt := newSchedulerTestOptimizer(t, 1)
	for i := 0; i < 17; i++ {
		sched.Step(opt)
	}
	raw, err := json.Marshal(sched)
	if err != nil {
		t.Fatal(err)
	}
	var restored CosineAnnealingWarmRestarts
	if err := json.Unmarshal(raw, &restored); err != nil {
		t.Fatal(err)
	}
	if restored.BaseLR != sched.BaseLR || restored.MinLR != sched.MinLR ||
		restored.T0 != sched.T0 || restored.TMult != sched.TMult || restored.StepCount != sched.StepCount {
		t.Fatalf("restored scheduler = %+v, want %+v", restored, *sched)
	}
	if math.Abs(restored.LR()-sched.LR()) > 1e-12 {
		t.Fatalf("restored LR = %v, want %v", restored.LR(), sched.LR())
	}
}

func TestCosineAnnealingWarmRestartsValidation(t *testing.T) {
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(0.1, 0, 0, 1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(0.1, 0, -1, 1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(0.1, 0, 1, -1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(0, 0, 1, 1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(-0.1, 0, 1, 1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(0.1, -1, 1, 1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(0.1, 0.2, 1, 1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(math.NaN(), 0, 1, 1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(math.Inf(1), 0, 1, 1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(math.Inf(-1), 0, 1, 1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(0.1, math.NaN(), 1, 1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(0.1, math.Inf(1), 1, 1) })
	expectSchedulerPanic(t, func() { NewCosineAnnealingWarmRestarts(0.1, math.Inf(-1), 1, 1) })
}
