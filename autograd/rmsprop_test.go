package autograd

import (
	"math"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func TestRMSpropPyTorchParity(t *testing.T) {
	const atol, rtol = 1e-6, 3e-6
	type stepWant struct {
		values   []float32
		square   []float32
		gradAvg  []float32
		momentum []float32
	}
	cases := []struct {
		name  string
		opts  RMSpropOptions
		steps []stepWant
	}{
		{
			name: "standard",
			opts: RMSpropOptions{LR: .01, Alpha: .9, Eps: 1e-8},
			steps: []stepWant{
				{
					values:   []float32{.96837723, -1.9683772, .46837723},
					square:   []float32{.025, .22500001, .4},
					gradAvg:  nil,
					momentum: nil,
				},
				{
					values:   []float32{.9398058, -1.9738489, .47643545},
					square:   []float32{.122500002, .20874999, .38499999},
					gradAvg:  nil,
					momentum: nil,
				},
			},
		},
		{
			name: "defaults",
			opts: RMSpropOptions{LR: .01},
			steps: []stepWant{
				{
					values: []float32{.9000002, -1.9, .40000004},
					square: []float32{.0025, .022499999, .04},
				},
				{
					values: []float32{.81046796, -1.9165205, .42436853},
					square: []float32{.012475, .022899998, .042100001},
				},
			},
		},
		{
			name: "momentum",
			opts: RMSpropOptions{LR: .01, Alpha: .9, Eps: 1e-8, Momentum: .9},
			steps: []stepWant{
				{
					values:   []float32{.96837723, -1.9683772, .46837723},
					square:   []float32{.025, .22500001, .4},
					momentum: []float32{3.162277, -3.1622777, 3.1622777},
				},
				{
					values:   []float32{.9113453, -1.9453884, .44797495},
					square:   []float32{.122500002, .20874999, .38499999},
					momentum: []float32{5.7031918, -2.2988741, 2.040227},
				},
			},
		},
		{
			name: "centered",
			opts: RMSpropOptions{LR: .01, Alpha: .9, Eps: 1e-8, Centered: true},
			steps: []stepWant{
				{
					values:  []float32{.9666667, -1.9666667, .46666667},
					square:  []float32{.025, .22500001, .4},
					gradAvg: []float32{.05, -.15, .2},
				},
				{
					values:  []float32{.9352746, -1.9723042, .47490782},
					square:  []float32{.122500002, .20874999, .38499999},
					gradAvg: []float32{.145, -.11, .13},
				},
			},
		},
		{
			name: "weight_decay",
			opts: RMSpropOptions{LR: .01, Alpha: .9, Eps: 1e-8, WeightDecay: .1},
			steps: []stepWant{
				{
					values: []float32{.96837723, -1.9683772, .46837723},
					square: []float32{.036, .289, .42025},
				},
				{
					values: []float32{.94030899, -1.9694191, .47555348},
					square: []float32{.15270531, .26038262, .39876062},
				},
			},
		},
		{
			name: "centered_momentum_decay",
			opts: RMSpropOptions{LR: .01, Alpha: .9, Eps: 1e-8, WeightDecay: .1, Momentum: .9, Centered: true},
			steps: []stepWant{
				{
					values:   []float32{.9666667, -1.9666667, .46666667},
					square:   []float32{.036, .289, .42025},
					gradAvg:  []float32{.06, -.17, .205},
					momentum: []float32{3.333333, -3.3333335, 3.3333333},
				},
				{
					values:   []float32{.90575701, -1.9377586, .44402644},
					square:   []float32{.15266778, .26038444, .39877611},
					gradAvg:  []float32{.16366667, -.14766666, .13916667},
					momentum: []float32{6.0909677, -2.89081, 2.2640233},
				},
			},
		},
	}
	initValues := []float32{1, -2, .5}
	grads := [][]float32{{.5, -1.5, 2}, {1, .25, -.5}}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := conv2dTestTensor(t, initValues, []int{3}, tensor.CPU, true)
			o := NewRMSprop([]Parameter{{Name: "w", Value: p}}, tc.opts)
			defer o.Close()
			if tc.name == "defaults" {
				if o.Alpha != 0.99 || o.Eps != 1e-8 {
					t.Fatalf("defaults alpha=%g eps=%g", o.Alpha, o.Eps)
				}
			}
			for i, want := range tc.steps {
				p.Grad = append([]float32(nil), grads[i]...)
				o.Step()
				conv2dClose(t, "value", p.Data, want.values, atol, rtol)
				conv2dClose(t, "square_avg", o.SquareAvg[0], want.square, atol, rtol)
				if want.gradAvg != nil {
					conv2dClose(t, "grad_avg", o.GradAvg[0], want.gradAvg, atol, rtol)
				}
				if want.momentum != nil {
					conv2dClose(t, "momentum", o.GradMomentum[0], want.momentum, atol, rtol)
				}
			}
		})
	}
}

func TestRMSpropConvergence(t *testing.T) {
	x := conv2dTestTensor(t, []float32{3}, []int{1}, tensor.CPU, true)
	o := NewRMSprop([]Parameter{{Name: "x", Value: x}}, RMSpropOptions{LR: .01, Alpha: .9})
	defer o.Close()
	for range 500 {
		x.Grad = []float32{2 * (x.Data[0] + 1)}
		o.Step()
	}
	if math.Abs(float64(x.Data[0]+1)) > 5e-3 {
		t.Fatalf("RMSprop did not converge: got %g want -1", x.Data[0])
	}
}

func TestRMSpropSkipsNilGradAndVersion(t *testing.T) {
	a := conv2dTestTensor(t, []float32{1, 2}, []int{2}, tensor.CPU, true)
	b := conv2dTestTensor(t, []float32{3}, []int{1}, tensor.CPU, true)
	o := NewRMSprop([]Parameter{{Name: "a", Value: a}, {Name: "b", Value: b}}, RMSpropOptions{LR: .01})
	defer o.Close()
	a.Grad = []float32{.5, -.5}
	b.Grad = nil
	va, vb := a.storage.version.Load(), b.storage.version.Load()
	o.Step()
	if a.storage.version.Load() != va+1 {
		t.Fatal("RMSprop did not bump updated parameter version")
	}
	if b.storage.version.Load() != vb {
		t.Fatal("RMSprop bumped skipped parameter version")
	}
	conv2dClose(t, "b unchanged", b.Data, []float32{3}, 0, 0)
	if b.Grad != nil {
		t.Fatal("RMSprop touched skipped gradient")
	}
	o.SetLearningRate(.1)
	if o.LearningRate() != .1 {
		t.Fatalf("learning rate = %g", o.LearningRate())
	}
	a.Grad = []float32{1, 1}
	o.ZeroGrad()
	if a.Grad != nil || b.Grad != nil {
		t.Fatal("RMSprop ZeroGrad did not clear gradients")
	}
}

func TestRMSpropValidation(t *testing.T) {
	p := conv2dTestTensor(t, []float32{1}, []int{1}, tensor.CPU, true)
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
	params := []Parameter{{Name: "w", Value: p}}
	bad := []struct {
		name string
		opts RMSpropOptions
	}{
		{"negative_lr", RMSpropOptions{LR: -1}},
		{"nan_lr", RMSpropOptions{LR: float32(math.NaN())}},
		{"inf_lr", RMSpropOptions{LR: float32(math.Inf(1))}},
		{"negative_alpha", RMSpropOptions{LR: .1, Alpha: -.1}},
		{"alpha_one", RMSpropOptions{LR: .1, Alpha: 1}},
		{"alpha_above_one", RMSpropOptions{LR: .1, Alpha: 1.2}},
		{"nan_alpha", RMSpropOptions{LR: .1, Alpha: float32(math.NaN())}},
		{"negative_eps", RMSpropOptions{LR: .1, Eps: -1e-8}},
		{"nan_eps", RMSpropOptions{LR: .1, Eps: float32(math.NaN())}},
		{"negative_momentum", RMSpropOptions{LR: .1, Momentum: -.1}},
		{"nan_momentum", RMSpropOptions{LR: .1, Momentum: float32(math.NaN())}},
		{"negative_decay", RMSpropOptions{LR: .1, WeightDecay: -.1}},
		{"nan_decay", RMSpropOptions{LR: .1, WeightDecay: float32(math.NaN())}},
	}
	for _, tc := range bad {
		mustPanic(tc.name, func() { NewRMSprop(params, tc.opts) })
	}
	mustPanic("nil_value", func() { NewRMSprop([]Parameter{{Name: "w"}}, RMSpropOptions{LR: .1}) })
	mustPanic("non_cpu", func() {
		NewRMSprop([]Parameter{{Name: "w", Value: &Tensor{Shape: []int{1}, Device: tensor.CUDA}}}, RMSpropOptions{LR: .1})
	})
	o := NewRMSprop(params, RMSpropOptions{LR: .1})
	mustPanic("negative_set_lr", func() { o.SetLearningRate(-1) })
	o.Close()
	mustPanic("step_after_close", func() { o.Step() })
}
