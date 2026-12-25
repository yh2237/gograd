package autograd

import (
	"encoding/json"
	"math"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func adamClose(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length %d != %d", name, len(got), len(want))
	}
	for i := range got {
		d := math.Abs(float64(got[i] - want[i]))
		if d > tol+tol*math.Abs(float64(want[i])) {
			t.Fatalf("%s[%d]: got %g want %g", name, i, got[i], want[i])
		}
	}
}

func adamTestParam(name string, values []float32) Parameter {
	v := Must(values, []int{len(values)}, true)
	return Parameter{Name: name, Value: v}
}

func adamReferenceRun(params []float32, gradsPerStep [][]float32, opts AdamOptions) ([]float32, [][]float32, [][]float32, [][]float32) {
	if opts.Beta1 == 0 {
		opts.Beta1 = .9
	}
	if opts.Beta2 == 0 {
		opts.Beta2 = .999
	}
	if opts.Eps == 0 {
		opts.Eps = 1e-8
	}
	out := append([]float32(nil), params...)
	n := len(params)
	m, v, vmax := make([]float32, n), make([]float32, n), make([]float32, n)
	steps := 0
	for _, grads := range gradsPerStep {
		if grads == nil {
			continue
		}
		steps++
		step := float64(steps)
		bc1 := 1 - math.Pow(float64(opts.Beta1), step)
		bc2 := 1 - math.Pow(float64(opts.Beta2), step)
		stepSize := float64(opts.LR) / bc1
		bc2Sqrt := math.Sqrt(bc2)
		for j := range out {
			g := float64(grads[j]) + float64(opts.WeightDecay)*float64(out[j])
			mi := float64(opts.Beta1)*float64(m[j]) + (1-float64(opts.Beta1))*g
			vi := float64(opts.Beta2)*float64(v[j]) + (1-float64(opts.Beta2))*g*g
			m[j], v[j] = float32(mi), float32(vi)
			dv := vi
			if opts.AMSGrad {
				if vi > float64(vmax[j]) {
					vmax[j] = float32(vi)
				}
				dv = float64(vmax[j])
			}
			denom := math.Sqrt(dv)/bc2Sqrt + float64(opts.Eps)
			out[j] = float32(float64(out[j]) - stepSize*float64(m[j])/denom)
		}
	}
	return out, [][]float32{m}, [][]float32{v}, [][]float32{vmax}
}

func TestAdamPyTorchParityCoupledDecayAndAMSGrad(t *testing.T) {
	initial := []float32{1, -2, .5}
	grads := [][]float32{{.5, -1.5, 2}, {1, .25, -.5}, {-0.3, 0.8, 0}}
	cases := []struct {
		name    string
		opts    AdamOptions
		amsgrad bool
	}{
		{"defaults", AdamOptions{LR: .01}, false},
		{"weight_decay", AdamOptions{LR: .01, WeightDecay: .1}, false},
		{"custom_betas", AdamOptions{LR: .01, Beta1: .8, Beta2: .9, Eps: 1e-6, WeightDecay: .02}, false},
		{"amsgrad", AdamOptions{LR: .01, Beta2: .5, WeightDecay: .1, AMSGrad: true}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := adamTestParam("w", initial)
			defer p.Value.Close()
			o := NewAdam([]Parameter{p}, tc.opts)
			defer o.Close()
			if tc.opts.Beta1 == 0 && o.Beta1 != .9 || tc.opts.Beta2 == 0 && o.Beta2 != .999 || tc.opts.Eps == 0 && o.Eps != 1e-8 {
				t.Fatalf("defaults not applied: %+v", o)
			}
			wantParams, wantM, wantV, wantMax := adamReferenceRun(initial, grads, tc.opts)
			for _, g := range grads {
				p.Value.Grad = append([]float32(nil), g...)
				o.Step()
			}
			adamClose(t, "params", p.Value.Data, wantParams, 2e-6)
			adamClose(t, "m", o.M[0], wantM[0], 2e-6)
			adamClose(t, "v", o.V[0], wantV[0], 2e-6)
			if tc.amsgrad {
				adamClose(t, "vmax", o.VMax[0], wantMax[0], 2e-6)
			} else if o.VMax != nil {
				t.Fatal("non-AMSGrad allocated vmax")
			}
			if o.StepCount != len(grads) {
				t.Fatalf("StepCount=%d want %d", o.StepCount, len(grads))
			}
		})
	}
}

func TestAdamCoupledDecayDiffersFromAdamWAndNilGrad(t *testing.T) {
	pAdam := adamTestParam("w", []float32{1})
	pAdamW := adamTestParam("w", []float32{1})
	adam := NewAdam([]Parameter{pAdam}, AdamOptions{LR: .1, WeightDecay: .1})
	adamW := NewAdamW([]Parameter{pAdamW}, .1, .1)
	defer adam.Close()
	defer adamW.Close()
	pAdam.Value.Grad = []float32{2}
	pAdamW.Value.Grad = []float32{2}
	adam.Step()
	adamW.Step()
	if math.Abs(float64(pAdam.Value.Data[0]-.9)) > 1e-6 {
		t.Fatalf("Adam coupled decay got %g want .9", pAdam.Value.Data[0])
	}
	if math.Abs(float64(pAdam.Value.Data[0]-pAdamW.Value.Data[0])) < 1e-3 {
		t.Fatalf("Adam and AdamW should differ: %g vs %g", pAdam.Value.Data[0], pAdamW.Value.Data[0])
	}

	// A nil gradient is skipped; a present zero gradient advances the step and moments.
	p := adamTestParam("w", []float32{1})
	o := NewAdam([]Parameter{p}, AdamOptions{LR: .1})
	defer o.Close()
	p.Value.Grad = []float32{2}
	o.Step()
	before := append([]float32(nil), p.Value.Data...)
	beforeM := append([]float32(nil), o.M[0]...)
	p.Value.Grad = nil
	o.Step()
	adamClose(t, "nil-grad skip", p.Value.Data, before, 0)
	adamClose(t, "nil-grad moment", o.M[0], beforeM, 0)
	p.Value.Grad = []float32{0}
	o.Step()
	if reflect.DeepEqual(p.Value.Data, before) {
		t.Fatal("zero gradient did not update parameter")
	}
	if o.steps[0] != 2 {
		t.Fatalf("per-parameter step = %d, want 2", o.steps[0])
	}
}

func TestAdamValidationAndZeroElement(t *testing.T) {
	// Zero-element leaves are accepted and Step is a no-op for them.
	empty := Must([]float32{}, []int{0}, true)
	defer empty.Close()
	o := NewAdam([]Parameter{{Name: "empty", Value: empty}}, AdamOptions{LR: .1})
	defer o.Close()
	empty.Grad = []float32{}
	o.Step()
	if o.StepCount != 1 {
		t.Fatalf("StepCount=%d want 1", o.StepCount)
	}
	state, err := o.State()
	if err != nil {
		t.Fatal(err)
	}
	if err := o.LoadState(state); err != nil {
		t.Fatal(err)
	}

	p := adamTestParam("w", []float32{1})
	defer p.Value.Close()
	for _, opts := range []AdamOptions{
		{LR: -1}, {LR: float32(math.NaN())}, {LR: .1, Beta1: 1}, {LR: .1, Beta2: -1},
		{LR: .1, Eps: -1}, {LR: .1, WeightDecay: -1},
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Fatalf("NewAdam accepted invalid options %+v", opts)
				}
			}()
			NewAdam([]Parameter{p}, opts)
		}()
	}
	dup := []Parameter{p, p}
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("NewAdam accepted duplicate parameter")
			}
		}()
		NewAdam(dup, AdamOptions{LR: .1})
	}()
}

func adamTestCUDAContext(t *testing.T) {
	t.Helper()
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(func() { ctx.Close() })
}

func TestAdamCPUCUDAParity(t *testing.T) {
	adamTestCUDAContext(t)
	initial := []float32{1, -2, .5, .25}
	steps := [][]float32{
		{.5, -1.5, 2, -.25},
		{1, .25, -.5, .75},
		{-0.3, 0.8, 0, .1},
	}
	for _, tc := range []struct {
		name string
		opts AdamOptions
	}{
		{"plain", AdamOptions{LR: .01, WeightDecay: .1}},
		{"amsgrad", AdamOptions{LR: .01, Beta1: .8, Beta2: .9, Eps: 1e-6, WeightDecay: .02, AMSGrad: true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cpuParam := adamTestParam("w", initial)
			defer cpuParam.Value.Close()
			cpuOpt := NewAdam([]Parameter{cpuParam}, tc.opts)
			defer cpuOpt.Close()

			gpuValue, err := New(append([]float32(nil), initial...), []int{len(initial)}, tensor.CUDA, true)
			if err != nil {
				t.Fatal(err)
			}
			defer gpuValue.Close()
			gpuOpt := NewAdam([]Parameter{{Name: "w", Value: gpuValue}}, tc.opts)
			defer gpuOpt.Close()

			for _, g := range steps {
				cpuParam.Value.Grad = append([]float32(nil), g...)
				cpuOpt.Step()
				if err := gpuValue.ensureGradGPU().CopyFromHost(floatBytes(g)); err != nil {
					t.Fatal(err)
				}
				gpuOpt.Step()
				got, err := gpuValue.ToHost()
				if err != nil {
					t.Fatal(err)
				}
				adamClose(t, "cpu/cuda", got, cpuParam.Value.Data, 2e-5)
			}
			cpuState, err := cpuOpt.State()
			if err != nil {
				t.Fatal(err)
			}
			gpuState, err := gpuOpt.State()
			if err != nil {
				t.Fatal(err)
			}
			for i := range cpuState.Moments {
				adamClose(t, "m parity", gpuState.Moments[i].M, cpuState.Moments[i].M, 2e-5)
				adamClose(t, "v parity", gpuState.Moments[i].V, cpuState.Moments[i].V, 2e-5)
				if tc.opts.AMSGrad {
					adamClose(t, "vmax parity", gpuState.Moments[i].VMax, cpuState.Moments[i].VMax, 2e-5)
				}
			}
		})
	}
}

func TestAdamSnapshotAndStateRoundTrip(t *testing.T) {
	p := adamTestParam("w", []float32{1, -2, .5})
	defer p.Value.Close()
	opts := AdamOptions{LR: .01, Beta1: .8, Beta2: .9, Eps: 1e-6, WeightDecay: .05, AMSGrad: true}
	opt := NewAdam([]Parameter{p}, opts)
	defer opt.Close()
	for _, g := range [][]float32{{.5, -1.5, 2}, {1, .25, -.5}, {-0.3, .8, 0.1}} {
		p.Value.Grad = append([]float32(nil), g...)
		opt.Step()
	}
	snap, err := opt.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	if snap.Kind != OptimizerKindAdam || snap.Version != 1 {
		t.Fatalf("unexpected snapshot kind/version: %+v", snap)
	}
	if err := opt.ValidateSnapshot(snap); err != nil {
		t.Fatal(err)
	}
	if err := opt.ValidateSnapshot(OptimizerSnapshot{Version: 1, Kind: "adamw", AdamW: snap.AdamW}); err == nil {
		t.Fatal("ValidateSnapshot accepted wrong kind")
	}

	resumedParam := adamTestParam("w", append([]float32(nil), p.Value.Data...))
	defer resumedParam.Value.Close()
	resumed := NewAdam([]Parameter{resumedParam}, AdamOptions{LR: .9})
	defer resumed.Close()
	if err := resumed.RestoreSnapshot(snap); err != nil {
		t.Fatal(err)
	}
	if resumed.LR != opts.LR || resumed.Beta1 != opts.Beta1 || resumed.Beta2 != opts.Beta2 ||
		resumed.Eps != opts.Eps || resumed.WeightDecay != opts.WeightDecay || !resumed.AMSGrad || resumed.StepCount != opt.StepCount {
		t.Fatalf("Adam configuration not restored: %+v", resumed)
	}
	next := []float32{0.2, -0.1, 0.4}
	p.Value.Grad = append([]float32(nil), next...)
	resumedParam.Value.Grad = append([]float32(nil), next...)
	opt.Step()
	resumed.Step()
	adamClose(t, "resumed weights", resumedParam.Value.Data, p.Value.Data, 0)
	wantSnap, err := opt.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	gotSnap, err := resumed.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(wantSnap, gotSnap) {
		t.Fatal("Adam snapshot diverged after resume")
	}
}

func TestAdamSafeTensorsRoundTrip(t *testing.T) {
	p := adamTestParam("w", []float32{.5, -.25})
	defer p.Value.Close()
	opt := NewAdam([]Parameter{p}, AdamOptions{LR: .01, WeightDecay: .1, AMSGrad: true})
	defer opt.Close()
	p.Value.Grad = []float32{.3, -.1}
	opt.Step()
	path := filepath.Join(t.TempDir(), "adam.safetensors")
	if err := opt.SaveSafeTensors(path); err != nil {
		t.Fatal(err)
	}
	p2 := adamTestParam("w", []float32{0, 0})
	q := NewAdam([]Parameter{p2}, AdamOptions{LR: .01})
	defer q.Close()
	if err := q.LoadSafeTensors(path); err != nil {
		t.Fatal(err)
	}
	want, err := opt.State()
	if err != nil {
		t.Fatal(err)
	}
	got, err := q.State()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("SafeTensors restored state %+v want %+v", got, want)
	}
}

func TestOneCycleLRMatchesOneCycleAndLRScheduler(t *testing.T) {
	opt := newSchedulerTestOptimizer(t, .5)
	sched := NewOneCycleLR(opt, .1, 10, .3)
	var _ LRScheduler = sched
	ref := NewOneCycle(.1, 10, .3)
	if sched.LR() != ref.LR() {
		t.Fatalf("initial LR %g want %g", sched.LR(), ref.LR())
	}
	if math.Abs(float64(opt.LearningRate()-float32(ref.LR()))) > 1e-9 {
		t.Fatalf("constructor did not set initial optimizer LR: %g want %g", opt.LearningRate(), float32(ref.LR()))
	}
	for step := 0; step <= 10; step++ {
		if sched.LR() != ref.LR() {
			t.Fatalf("step %d LR %g want %g", step, sched.LR(), ref.LR())
		}
		if math.Abs(float64(opt.LearningRate()-float32(sched.LR()))) > 1e-9 {
			t.Fatalf("step %d optimizer LR %g want %g", step, opt.LearningRate(), sched.LR())
		}
		if sched.Updates() != ref.StepCount {
			t.Fatalf("step %d updates %d want %d", step, sched.Updates(), ref.StepCount)
		}
		sched.Step(opt)
		ref.Step(opt)
	}
}

func TestOneCycleLRStateAndSequentialJSON(t *testing.T) {
	opt := newSchedulerTestOptimizer(t, .1)
	sched := NewOneCycleLR(opt, .1, 10, .3)
	for range 3 {
		sched.Step(opt)
	}
	state := sched.State()
	if state.StepCount != 3 || state.Total != 10 || state.MaxLR != .1 || state.Kind != "onecycle" {
		t.Fatalf("unexpected state: %+v", state)
	}
	restored := NewOneCycleLR(nil, .01, 5, .5)
	if err := restored.LoadState(state); err != nil {
		t.Fatal(err)
	}
	if restored.LR() != sched.LR() || restored.StepCount != sched.StepCount {
		t.Fatalf("restored OneCycleLR diverged: %+v vs %+v", restored, sched)
	}
	bad := state
	bad.Total = 1
	if err := restored.LoadState(bad); err == nil {
		t.Fatal("LoadState accepted invalid state")
	}

	seq := NewSequentialLR([]LRScheduler{
		NewOneCycleLR(opt, .1, 4, .3),
		NewCosineAnnealingLR(.1, .001, 4, 0),
	}, []int{4})
	var _ LRScheduler = seq
	for range 3 {
		seq.Step(opt)
	}
	raw, err := json.Marshal(seq)
	if err != nil {
		t.Fatal(err)
	}
	var decoded SequentialLR
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(&decoded, seq) {
		t.Fatalf("SequentialLR JSON round-trip diverged:\n got %+v\nwant %+v", decoded, *seq)
	}
	for range 4 {
		seq.Step(opt)
		decoded.Step(opt)
		if decoded.LR() != seq.LR() {
			t.Fatalf("SequentialLR LR diverged: %g vs %g", decoded.LR(), seq.LR())
		}
	}
}

func TestOneCycleLRTargetsOptimizerAndCheckpointExtras(t *testing.T) {
	p := conv2dTestTensor(t, []float32{1, 2, 3, 4}, []int{4}, tensor.CPU, true)
	m := &Module{Parameters: []Parameter{{Name: "w", Value: p}}}
	opt := NewAdamW(m.NamedParameters(), .01, 0)
	defer opt.Close()
	sched := NewOneCycleLR(opt, .1, 12, .3)
	for range 3 {
		p.Grad = []float32{.1, -.2, .3, -.4}
		opt.Step()
		sched.Step(opt)
	}
	if math.Abs(float64(opt.LearningRate()-float32(sched.LR()))) > 1e-9 {
		t.Fatalf("Step did not set optimizer LR: %g vs %g", opt.LearningRate(), sched.LR())
	}
	path := filepath.Join(t.TempDir(), "onecycle_lr.safetensors")
	if err := SaveTrainingCheckpointWithExtras(path, m, opt, nil, TrainingCheckpointExtras{Scheduler: sched}, map[string]string{"run": "onecycle"}); err != nil {
		t.Fatal(err)
	}
	p2 := conv2dTestTensor(t, []float32{0, 0, 0, 0}, []int{4}, tensor.CPU, true)
	m2 := &Module{Parameters: []Parameter{{Name: "w", Value: p2}}}
	opt2 := NewAdamW(m2.NamedParameters(), .01, 0)
	defer opt2.Close()
	sched2 := &OneCycleLR{}
	meta, err := LoadTrainingCheckpointWithExtras(path, m2, opt2, nil, TrainingCheckpointExtras{Scheduler: sched2})
	if err != nil {
		t.Fatal(err)
	}
	if meta["run"] != "onecycle" {
		t.Fatalf("metadata run=%q", meta["run"])
	}
	if sched2.StepCount != sched.StepCount || sched2.LR() != sched.LR() {
		t.Fatalf("restored OneCycleLR diverged: %+v vs %+v", sched2, sched)
	}
	if !reflect.DeepEqual(m.StateDict(), m2.StateDict()) {
		t.Fatal("model state diverged after extras checkpoint load")
	}
}
