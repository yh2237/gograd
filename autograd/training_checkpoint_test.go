package autograd

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/data"
	"github.com/yh2237/gograd/tensor"
)

func TestTrainingCheckpointResume(t *testing.T) {
	for _, device := range []tensor.Device{tensor.CPU, tensor.CUDA} {
		t.Run(string(device), func(t *testing.T) {
			if device == tensor.CUDA {
				if !cuda.Available() {
					t.Skip("CUDA unavailable")
				}
				ctx, err := NewCUDAContext()
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { ctx.Close() })
			}
			newRun := func() (*Module, *AdamW, *OneCycle, *data.IndexSampler) {
				p, err := New([]float32{.3, -.7}, []int{1, 1, 2}, device, true)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { p.Close() })
				m := &Module{Parameters: []Parameter{{Name: "weight", Value: p}}}
				o := NewAdamW(m.NamedParameters(), .01, .02)
				t.Cleanup(o.Close)
				c := NewOneCycle(.01, 8, .3)
				o.LR = float32(c.LR())
				s, err := data.NewIndexSampler(8, data.SamplerOptions{Shuffle: true, Seed: 7})
				if err != nil {
					t.Fatal(err)
				}
				return m, o, c, s
			}
			m, opt, schedule, sampler := newRun()
			step := func(module *Module, optimizer *AdamW, c *OneCycle, s *data.IndexSampler) float32 {
				batch, err := s.Peek(1)
				if err != nil {
					t.Fatal(err)
				}
				if err := s.Advance(1); err != nil {
					t.Fatal(err)
				}
				index := batch[0]
				x, err := New([]float32{float32(index + 1), float32(index + 2)}, []int{1, 1, 2}, device, false)
				if err != nil {
					t.Fatal(err)
				}
				defer x.Close()
				target, err := Zeros([]int{1, 1, 2}, device, false)
				if err != nil {
					t.Fatal(err)
				}
				defer target.Close()
				optimizer.ZeroGrad()
				loss := MSELoss(Mul(module.Parameters[0].Value, x), target, LossOptions{})
				defer loss.ReleaseGraph()
				values, err := loss.ToHost()
				if err != nil {
					t.Fatal(err)
				}
				if err := loss.Backward(); err != nil {
					t.Fatal(err)
				}
				optimizer.Step()
				c.Step(optimizer)
				return values[0]
			}
			for i := 0; i < 3; i++ {
				step(m, opt, schedule, sampler)
			}
			payload, err := json.Marshal(sampler.State())
			if err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "training.safetensors")
			if err := SaveTrainingCheckpoint(path, m, opt, schedule, map[string]string{"sampler": string(payload)}); err != nil {
				t.Fatal(err)
			}
			resumedModel, resumedOpt, resumedSchedule, resumedSampler := newRun()
			// Hyperparameters must be restored, not inherited from new defaults.
			resumedOpt.LR, resumedOpt.WeightDecay, resumedOpt.Beta1 = .9, .7, .8
			metadata, err := LoadTrainingCheckpoint(path, resumedModel, resumedOpt, resumedSchedule)
			if err != nil {
				t.Fatal(err)
			}
			var sampleState data.IndexSamplerState
			if err := json.Unmarshal([]byte(metadata["sampler"]), &sampleState); err != nil {
				t.Fatal(err)
			}
			if err := resumedSampler.LoadState(sampleState); err != nil {
				t.Fatal(err)
			}
			for i := 3; i < 8; i++ {
				want := step(m, opt, schedule, sampler)
				got := step(resumedModel, resumedOpt, resumedSchedule, resumedSampler)
				if math.Abs(float64(want-got)) > 1e-7 {
					t.Fatalf("loss at step %d: %g != %g", i, got, want)
				}
			}
			if !reflect.DeepEqual(m.StateDict(), resumedModel.StateDict()) {
				t.Fatal("resumed model diverged")
			}
			wantState, _ := opt.State()
			gotState, _ := resumedOpt.State()
			if !reflect.DeepEqual(wantState, gotState) || !reflect.DeepEqual(schedule, resumedSchedule) || !reflect.DeepEqual(sampler.State(), resumedSampler.State()) {
				t.Fatal("resumed optimizer/scheduler/sampler diverged")
			}
			// Atomic replacement of an existing checkpoint must also work.
			if err := SaveTrainingCheckpoint(path, m, opt, schedule, nil); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestOptimizerRejectsStateBeforeMutation(t *testing.T) {
	a, b := testParameter(t, []float32{1, 2}), testParameter(t, []float32{3, 4})
	a.Name, b.Name = "first", "second"
	opt := NewAdamW([]Parameter{a, b}, .01, .1)
	state, err := opt.State()
	if err != nil {
		t.Fatal(err)
	}
	state.Moments[0].M[0] = 5
	state.Shapes[1] = []int{1, 2}
	if err := opt.LoadState(state); err == nil {
		t.Fatal("accepted different parameter shape")
	}
	if opt.M[0][0] != 0 {
		t.Fatal("invalid state partially modified optimizer")
	}
	state.Shapes[1] = []int{2}
	state.StepCount = -1
	if err := opt.LoadState(state); err == nil {
		t.Fatal("accepted negative step")
	}
}

func TestRecursiveTrainingMode(t *testing.T) {
	dropout := &DropoutLayer{Training: true}
	leaf := &Module{OnTrainingChange: dropout.Train}
	root := &Module{Children: []NamedModule{{Name: "branch", Module: &Module{Children: []NamedModule{{Name: "leaf", Module: leaf}}}}}}
	SetTraining(false, root)
	if root.Training || leaf.Training || dropout.Training {
		t.Fatal("eval did not reach nested dropout")
	}
	SetTraining(true, root)
	if !root.Training || !leaf.Training || !dropout.Training {
		t.Fatal("train did not reach nested dropout")
	}
}

func TestSafeTensorsRejectsOverflowAndOverlap(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state.safetensors")
	header := map[string]any{
		"first":  safeHeader{"F32", []int{1}, [2]int{0, 4}},
		"second": safeHeader{"F32", []int{1}, [2]int{0, 4}},
	}
	write := func() {
		data, _ := json.Marshal(header)
		file := make([]byte, 8)
		for i := 0; i < 8; i++ {
			file[i] = byte(uint64(len(data)) >> (8 * i))
		}
		file = append(append(file, data...), make([]byte, 4)...)
		if err := os.WriteFile(path, file, 0600); err != nil {
			t.Fatal(err)
		}
	}
	write()
	if _, _, err := readSafetensors(path); err == nil {
		t.Fatal("accepted overlapping tensor ranges")
	}
	header["first"] = safeHeader{"F32", []int{math.MaxInt, 4}, [2]int{0, 4}}
	write()
	if _, _, err := readSafetensors(path); err == nil {
		t.Fatal("accepted overflowing shape")
	}
}

func TestTrainingCheckpointRejectsBeforeCopy(t *testing.T) {
	p := testParameter(t, []float32{1, 2})
	module := &Module{Parameters: []Parameter{p}}
	opt := NewAdamW(module.NamedParameters(), .01, .1)
	schedule := NewOneCycle(.01, 8, .3)
	opt.LR = float32(schedule.LR())
	path := filepath.Join(t.TempDir(), "training.safetensors")
	if err := SaveTrainingCheckpoint(path, module, opt, schedule, nil); err != nil {
		t.Fatal(err)
	}
	entries, metadata, err := readSafetensors(path)
	if err != nil {
		t.Fatal(err)
	}
	entry := entries["model.weight"]
	entry.Values[0] = 99
	entries["model.weight"] = entry
	var state OptimizerState
	json.Unmarshal([]byte(metadata["optimizer"]), &state)
	state.Beta1 = 2
	data, _ := json.Marshal(state)
	metadata["optimizer"] = string(data)
	if err := writeSafetensors(path, entries, metadata); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadTrainingCheckpoint(path, module, opt, schedule); err == nil {
		t.Fatal("accepted invalid optimizer configuration")
	}
	if p.Value.Data[0] != 1 || opt.Beta1 != .9 || schedule.StepCount != 0 {
		t.Fatal("invalid checkpoint changed live state")
	}
	before, _ := os.ReadFile(path)
	if err := writeSafetensors(path, map[string]safeTensorEntry{"bad": {Shape: []int{10}, Values: []float32{1}}}, nil); err == nil {
		t.Fatal("accepted mismatched save shape")
	}
	after, _ := os.ReadFile(path)
	if !reflect.DeepEqual(before, after) {
		t.Fatal("failed save replaced existing checkpoint")
	}
}

func TestOneCycleSinglePointWarmup(t *testing.T) {
	c := NewOneCycle(.002, 10, .1)
	for i := 0; i <= c.Total; i++ {
		c.StepCount = i
		lr := c.LR()
		if math.IsNaN(lr) || math.IsInf(lr, 0) {
			t.Fatalf("non-finite LR at step %d", i)
		}
	}
}

func TestTrainingCheckpointRMSpropWithExtras(t *testing.T) {
	initial := []float32{1, -2, .5, .25}
	newModel := func(values []float32) *Module {
		p, err := New(append([]float32(nil), values...), []int{2, 2}, tensor.CPU, true)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { p.Close() })
		return &Module{Parameters: []Parameter{{Name: "weight", Value: p}}}
	}
	step := func(m *Module, o *RMSprop, s *MultiStepLR) {
		o.ZeroGrad()
		loss := Sum(Mul(m.Parameters[0].Value, m.Parameters[0].Value), 0, 1)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		loss.ReleaseGraph()
		o.Step()
		s.Step(o)
	}
	m := newModel(initial)
	opt := NewRMSprop(m.NamedParameters(), RMSpropOptions{LR: .05, Alpha: .9, Eps: 1e-8, WeightDecay: .01, Momentum: .9, Centered: true})
	t.Cleanup(opt.Close)
	sched := NewMultiStepLR(.05, []int{2, 4}, .5)
	for range 3 {
		step(m, opt, sched)
	}
	wantSnap, err := opt.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "rmsprop.safetensors")
	if err := SaveTrainingCheckpointWithExtras(path, m, opt, nil, TrainingCheckpointExtras{Scheduler: sched}, map[string]string{"epoch": "3"}); err != nil {
		t.Fatal(err)
	}

	resumedModel := newModel([]float32{0, 0, 0, 0})
	resumedOpt := NewRMSprop(resumedModel.NamedParameters(), RMSpropOptions{LR: .9, Alpha: .5, Eps: .1, WeightDecay: 0, Momentum: 0, Centered: false})
	t.Cleanup(resumedOpt.Close)
	resumedSched := NewMultiStepLR(.99, []int{10}, .1)
	meta, err := LoadTrainingCheckpointWithExtras(path, resumedModel, resumedOpt, nil, TrainingCheckpointExtras{Scheduler: resumedSched})
	if err != nil {
		t.Fatal(err)
	}
	if meta["epoch"] != "3" {
		t.Fatalf("meta epoch=%q want 3", meta["epoch"])
	}
	if resumedOpt.StepCount != opt.StepCount || resumedOpt.LR != opt.LR || resumedOpt.Alpha != opt.Alpha || resumedOpt.Eps != opt.Eps ||
		resumedOpt.WeightDecay != opt.WeightDecay || resumedOpt.Momentum != opt.Momentum || resumedOpt.Centered != opt.Centered {
		t.Fatalf("RMSprop configuration was not restored: %+v vs %+v", resumedOpt, opt)
	}
	gotSnap, err := resumedOpt.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(wantSnap, gotSnap) {
		t.Fatal("RMSprop snapshot diverged after load")
	}
	if !reflect.DeepEqual(sched, resumedSched) {
		t.Fatal("MultiStepLR state diverged after load")
	}
	for i := 0; i < 3; i++ {
		step(m, opt, sched)
		step(resumedModel, resumedOpt, resumedSched)
		if !reflect.DeepEqual(m.StateDict(), resumedModel.StateDict()) {
			t.Fatalf("model diverged at resumed step %d", i)
		}
		want, _ := opt.Snapshot()
		got, _ := resumedOpt.Snapshot()
		if !reflect.DeepEqual(want, got) {
			t.Fatalf("RMSprop state diverged at resumed step %d", i)
		}
		if sched.StepCount != resumedSched.StepCount || sched.LR() != resumedSched.LR() || opt.LR != resumedOpt.LR {
			t.Fatalf("scheduler diverged at resumed step %d", i)
		}
	}
}

func TestTrainingCheckpointRMSpropOneCycle(t *testing.T) {
	p, err := New([]float32{1, -1, .5}, []int{3}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	m := &Module{Parameters: []Parameter{{Name: "weight", Value: p}}}
	opt := NewRMSprop(m.NamedParameters(), RMSpropOptions{LR: .01, Alpha: .9, Momentum: .5})
	defer opt.Close()
	sched := NewOneCycle(.01, 8, .3)
	opt.LR = float32(sched.LR())
	step := func(m *Module, o *RMSprop, s *OneCycle) {
		o.ZeroGrad()
		loss := Sum(Mul(m.Parameters[0].Value, m.Parameters[0].Value), 0)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		loss.ReleaseGraph()
		o.Step()
		s.Step(o)
	}
	for range 3 {
		step(m, opt, sched)
	}
	path := filepath.Join(t.TempDir(), "rmsprop_onecycle.safetensors")
	if err := SaveTrainingCheckpoint(path, m, opt, sched, map[string]string{"run": "rmsprop"}); err != nil {
		t.Fatal(err)
	}
	p2, err := New([]float32{0, 0, 0}, []int{3}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer p2.Close()
	m2 := &Module{Parameters: []Parameter{{Name: "weight", Value: p2}}}
	opt2 := NewRMSprop(m2.NamedParameters(), RMSpropOptions{LR: .5})
	defer opt2.Close()
	sched2 := NewOneCycle(.01, 8, .3)
	meta, err := LoadTrainingCheckpoint(path, m2, opt2, sched2)
	if err != nil || meta["run"] != "rmsprop" {
		t.Fatalf("RMSprop checkpoint restore: %v", err)
	}
	for i := 3; i < 6; i++ {
		step(m, opt, sched)
		step(m2, opt2, sched2)
		if !reflect.DeepEqual(m.StateDict(), m2.StateDict()) {
			t.Fatalf("model diverged at step %d", i)
		}
		want, _ := opt.Snapshot()
		got, _ := opt2.Snapshot()
		if !reflect.DeepEqual(want, got) {
			t.Fatalf("RMSprop state diverged at step %d", i)
		}
		if !reflect.DeepEqual(sched, sched2) {
			t.Fatalf("OneCycle state diverged at step %d", i)
		}
	}
}

func TestDropoutLayerAutoSeedAndSequential(t *testing.T) {
	values := make([]float32, 64)
	for i := range values {
		values[i] = float32(i + 1)
	}
	x, err := New(append([]float32(nil), values...), []int{8, 8}, tensor.CPU, false)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	host := func(y *Tensor) []float32 {
		t.Helper()
		v, err := y.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		y.ReleaseGraph()
		return v
	}

	d1 := NewDropoutLayer(.5, 42)
	d2 := NewDropoutLayer(.5, 42)
	if !d1.Training {
		t.Fatal("NewDropoutLayer should start in training mode")
	}
	first := host(d1.ForwardAuto(x))
	second := host(d2.ForwardAuto(x))
	explicit := host(Dropout(x, .5, 42, true))
	if !reflect.DeepEqual(first, second) || !reflect.DeepEqual(first, explicit) {
		t.Fatal("ForwardAuto did not match deterministic seed 42")
	}
	if d1.Seed != 43 || d2.Seed != 43 {
		t.Fatalf("seed did not increment deterministically: %d, %d", d1.Seed, d2.Seed)
	}
	next := host(d1.ForwardAuto(x))
	explicitNext := host(Dropout(x, .5, 43, true))
	if !reflect.DeepEqual(next, explicitNext) {
		t.Fatal("ForwardAuto did not increment seed to 43")
	}

	layer := NewDropoutLayer(.5, 7)
	seq := Sequential{layer.AsTensorLayer()}
	seq.Train(false)
	if layer.Training {
		t.Fatal("Sequential.Train(false) did not reach DropoutLayer")
	}
	evalOut := host(seq.Forward(x))
	if !reflect.DeepEqual(evalOut, values) {
		t.Fatal("dropout modified output in eval mode")
	}
	if layer.Seed != 8 {
		t.Fatalf("eval call did not advance seed: %d", layer.Seed)
	}
	seq.Train(true)
	if !layer.Training {
		t.Fatal("Sequential.Train(true) did not reach DropoutLayer")
	}
	trainOut := host(seq.Forward(x))
	if !reflect.DeepEqual(trainOut, host(Dropout(x, .5, 8, true))) {
		t.Fatal("sequential dropout did not use the next deterministic seed")
	}
	if reflect.DeepEqual(trainOut, values) {
		t.Fatal("dropout had no effect in training mode")
	}

	sa := Sequential{NewDropoutLayer(.25, 99).AsTensorLayer()}
	sb := Sequential{NewDropoutLayer(.25, 99).AsTensorLayer()}
	if !reflect.DeepEqual(host(sa.Forward(x)), host(sb.Forward(x))) {
		t.Fatal("Sequential dropout sequences are not reproducible")
	}
}
