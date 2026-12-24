package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"sync"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

type robustViewOperand struct {
	name  string
	data  []float32
	shape []int
	grad  bool
	view  func(*Tensor) *Tensor
}

func robustValues(n, seed int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(math.Sin(float64(i*3+seed)*0.37)) * 1.2
	}
	return out
}

func robustWeightedLoss(t *testing.T, out *Tensor) *Tensor {
	t.Helper()
	weights := make([]float32, out.Numel())
	for i := range weights {
		weights[i] = float32((i*7)%11-5) * 0.13
	}
	w := Must(weights, append([]int(nil), out.Shape...), false)
	t.Cleanup(w.Close)
	return SumAll(Mul(out, w))
}

func robustViewGrad(t *testing.T, base *Tensor, shape []int, view func(*Tensor) *Tensor) []float32 {
	t.Helper()
	if base.Grad == nil {
		t.Fatalf("gradient missing for shape %v", base.Shape)
	}
	physical := append([]float32(nil), base.Grad...)
	if len(physical) != base.Numel() {
		t.Fatalf("gradient length %d != %d", len(physical), base.Numel())
	}
	if view == nil {
		return physical
	}
	g := Must(physical, shape, false)
	defer g.Close()
	v := view(g)
	out, err := v.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func robustRunViewOp(t *testing.T, name string, operands []robustViewOperand, apply func([]*Tensor) *Tensor) {
	t.Helper()
	bases := make([]*Tensor, len(operands))
	views := make([]*Tensor, len(operands))
	values := make([][]float32, len(operands))
	shapes := make([][]int, len(operands))
	for i, op := range operands {
		base := Must(append([]float32(nil), op.data...), op.shape, op.grad)
		bases[i] = base
		t.Cleanup(base.Close)
		v := base
		if op.view != nil {
			v = op.view(base)
		}
		views[i] = v
		host, err := v.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		values[i] = host
		shapes[i] = append([]int(nil), v.Shape...)
	}
	outView := apply(views)
	lossView := robustWeightedLoss(t, outView)

	contigs := make([]*Tensor, len(operands))
	for i, op := range operands {
		c := Must(append([]float32(nil), values[i]...), shapes[i], op.grad)
		contigs[i] = c
		t.Cleanup(c.Close)
	}
	outContig := apply(contigs)
	lossContig := robustWeightedLoss(t, outContig)

	gotView, err := outView.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	gotContig, err := outContig.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, name+" forward", gotView, gotContig, 2e-5, 2e-5)
	if err := lossView.Backward(); err != nil {
		t.Fatalf("%s view backward: %v", name, err)
	}
	if err := lossContig.Backward(); err != nil {
		t.Fatalf("%s contiguous backward: %v", name, err)
	}
	for i, op := range operands {
		if !op.grad {
			continue
		}
		gv := robustViewGrad(t, bases[i], op.shape, op.view)
		if contigs[i].Grad == nil {
			t.Fatalf("%s %s contiguous gradient missing", name, op.name)
		}
		conv2dClose(t, name+" grad "+op.name, gv, contigs[i].Grad, 3e-5, 3e-5)
	}
	lossView.ReleaseGraph()
	lossContig.ReleaseGraph()
	outView.ReleaseGraph()
	outContig.ReleaseGraph()
}

func TestNonContiguousViewOps(t *testing.T) {
	transpose := func(i, j int) func(*Tensor) *Tensor {
		return func(x *Tensor) *Tensor { return Transpose(x, i, j) }
	}
	slice := func(axis, start, end int) func(*Tensor) *Tensor {
		return func(x *Tensor) *Tensor { return Slice(x, axis, start, end) }
	}

	tests := []struct {
		name     string
		operands []robustViewOperand
		apply    func([]*Tensor) *Tensor
	}{
		{
			name: "Add",
			operands: []robustViewOperand{
				{name: "a", data: robustValues(12, 1), shape: []int{3, 4}, grad: true, view: slice(1, 1, 4)},
				{name: "b", data: robustValues(9, 2), shape: []int{3, 3}, grad: true, view: transpose(0, 1)},
			},
			apply: func(x []*Tensor) *Tensor { return Add(x[0], x[1]) },
		},
		{
			name: "Mul",
			operands: []robustViewOperand{
				{name: "a", data: robustValues(12, 3), shape: []int{3, 4}, grad: true, view: slice(1, 1, 4)},
				{name: "b", data: robustValues(9, 4), shape: []int{3, 3}, grad: true, view: transpose(0, 1)},
			},
			apply: func(x []*Tensor) *Tensor { return Mul(x[0], x[1]) },
		},
		{
			name: "MatMul",
			operands: []robustViewOperand{
				{name: "a", data: robustValues(6, 5), shape: []int{3, 2}, grad: true, view: transpose(0, 1)},
				{name: "b", data: robustValues(15, 6), shape: []int{3, 5}, grad: true, view: slice(1, 0, 4)},
			},
			apply: func(x []*Tensor) *Tensor { return MatMul(x[0], x[1]) },
		},
		{
			name: "Softmax",
			operands: []robustViewOperand{
				{name: "x", data: robustValues(10, 7), shape: []int{2, 5}, grad: true, view: slice(1, 1, 5)},
			},
			apply: func(x []*Tensor) *Tensor { return Softmax(x[0], 1) },
		},
		{
			name: "LayerNorm",
			operands: []robustViewOperand{
				{name: "x", data: robustValues(18, 8), shape: []int{3, 6}, grad: true, view: slice(1, 1, 5)},
				{name: "w", data: robustValues(4, 9), shape: []int{4}, grad: true},
				{name: "b", data: robustValues(4, 10), shape: []int{4}, grad: true},
			},
			apply: func(x []*Tensor) *Tensor { return LayerNorm(x[0], x[1], x[2], 1e-5) },
		},
		{
			name: "RMSNormLast",
			operands: []robustViewOperand{
				{name: "x", data: robustValues(12, 11), shape: []int{4, 3}, grad: true, view: transpose(0, 1)},
				{name: "w", data: robustValues(4, 12), shape: []int{4}, grad: true},
			},
			apply: func(x []*Tensor) *Tensor { return RMSNormLast(x[0], x[1], 1e-5) },
		},
		{
			name: "BiasGELU",
			operands: []robustViewOperand{
				{name: "x", data: robustValues(18, 13), shape: []int{3, 6}, grad: true, view: slice(1, 1, 5)},
				{name: "b", data: robustValues(4, 14), shape: []int{4}, grad: true},
			},
			apply: func(x []*Tensor) *Tensor { return BiasGELU(x[0], x[1]) },
		},
		{
			name: "BiasResidual",
			operands: []robustViewOperand{
				{name: "x", data: robustValues(18, 15), shape: []int{3, 6}, grad: true, view: slice(1, 1, 5)},
				{name: "b", data: robustValues(4, 16), shape: []int{4}, grad: true},
				{name: "residual", data: robustValues(12, 17), shape: []int{4, 3}, grad: true, view: transpose(0, 1)},
			},
			apply: func(x []*Tensor) *Tensor { return BiasResidual(x[0], x[1], x[2]) },
		},
		{
			name: "GeGLU",
			operands: []robustViewOperand{
				{name: "x", data: robustValues(18, 18), shape: []int{3, 6}, grad: true, view: slice(1, 1, 5)},
			},
			apply: func(x []*Tensor) *Tensor { return GeGLU(x[0]) },
		},
		{
			name: "SwiGLUProjection",
			operands: []robustViewOperand{
				{name: "x", data: robustValues(8, 19), shape: []int{4, 2}, grad: true, view: transpose(0, 1)},
				{name: "w1", data: robustValues(12, 20), shape: []int{4, 3}, grad: true, view: transpose(0, 1)},
				{name: "w2", data: robustValues(12, 21), shape: []int{3, 4}, grad: true, view: transpose(0, 1)},
				{name: "w3", data: robustValues(12, 22), shape: []int{4, 3}, grad: true, view: transpose(0, 1)},
			},
			apply: func(x []*Tensor) *Tensor { return SwiGLUProjection(x[0], x[1], x[2], x[3]) },
		},
		{
			name: "Clamp",
			operands: []robustViewOperand{
				{name: "x", data: robustValues(12, 23), shape: []int{4, 3}, grad: true, view: transpose(0, 1)},
			},
			apply: func(x []*Tensor) *Tensor { return Clamp(x[0], -0.5, 0.65) },
		},
		{
			name: "LeakyReLU",
			operands: []robustViewOperand{
				{name: "x", data: robustValues(18, 24), shape: []int{3, 6}, grad: true, view: slice(1, 1, 5)},
			},
			apply: func(x []*Tensor) *Tensor { return LeakyReLU(x[0], 0.15) },
		},
		{
			name: "Conv1d",
			operands: []robustViewOperand{
				{name: "x", data: robustValues(20, 25), shape: []int{2, 2, 5}, grad: true, view: transpose(1, 2)},
				{name: "w", data: robustValues(18, 26), shape: []int{3, 3, 2}, grad: true, view: transpose(1, 2)},
				{name: "b", data: robustValues(3, 27), shape: []int{3}, grad: true},
			},
			apply: func(x []*Tensor) *Tensor { return Conv1d(x[0], x[1], x[2], 1) },
		},
		{
			name: "Conv2d",
			operands: []robustViewOperand{
				{name: "x", data: robustValues(40, 28), shape: []int{1, 2, 4, 5}, grad: true, view: slice(3, 0, 4)},
				{name: "w", data: robustValues(72, 29), shape: []int{3, 2, 3, 4}, grad: true, view: slice(3, 0, 3)},
				{name: "b", data: robustValues(3, 30), shape: []int{3}, grad: true},
			},
			apply: func(x []*Tensor) *Tensor {
				return Conv2d(x[0], x[1], x[2], Conv2dOptions{})
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			for _, op := range tc.operands {
				base := Must(append([]float32(nil), op.data...), op.shape, op.grad)
				var v *Tensor = base
				if op.view != nil {
					v = op.view(base)
				}
				if op.view != nil && v.IsContiguous() {
					base.Close()
					t.Fatalf("%s operand %s view is unexpectedly contiguous", tc.name, op.name)
				}
				base.Close()
			}
			robustRunViewOp(t, tc.name, tc.operands, tc.apply)
		})
	}
}

func TestZeroLengthTensors(t *testing.T) {
	for _, shape := range [][]int{{0, 4}, {2, 0}, {0}, {0, 3, 2}} {
		x, err := New(nil, shape, tensor.CPU, true)
		if err != nil {
			t.Fatalf("New(%v): %v", shape, err)
		}
		if x.Numel() != 0 {
			t.Fatalf("New(%v) numel %d", shape, x.Numel())
		}
		if got, err := x.ToHost(); err != nil || len(got) != 0 {
			t.Fatalf("ToHost(%v) = %v, %v", shape, got, err)
		}
		z, err := Zeros(shape, tensor.CPU, true)
		if err != nil || z.Numel() != 0 {
			t.Fatalf("Zeros(%v) = %v, %v", shape, z, err)
		}
		z.Close()
		contig := x.Contiguous()
		if contig.Numel() != 0 {
			t.Fatalf("Contiguous(%v) numel %d", shape, contig.Numel())
		}
		loss := SumAll(Add(Mul(x, x), Clamp(x, -1, 1)))
		if err := loss.Backward(); err != nil {
			t.Fatalf("backward %v: %v", shape, err)
		}
		loss.ReleaseGraph()
		contig.ReleaseGraph()
		x.Close()
	}

	for _, shape := range [][]int{{0, 4}, {2, 0}} {
		x := Must(nil, shape, true)
		checks := []struct {
			name string
			fn   func() *Tensor
		}{
			{"Add", func() *Tensor { return Add(x, x) }},
			{"Mul", func() *Tensor { return Mul(x, x) }},
			{"Clamp", func() *Tensor { return Clamp(x, -1, 1) }},
			{"LeakyReLU", func() *Tensor { return LeakyReLU(x, 0.1) }},
			{"ReLU", func() *Tensor { return ReLU(x) }},
			{"GELU", func() *Tensor { return GELU(x, false) }},
			{"SumAll", func() *Tensor { return SumAll(x) }},
		}
		for _, tc := range checks {
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Fatalf("%v %s panicked: %v", shape, tc.name, r)
					}
				}()
				out := tc.fn()
				loss := SumAll(out)
				if err := loss.Backward(); err != nil {
					t.Fatalf("%v %s backward: %v", shape, tc.name, err)
				}
				loss.ReleaseGraph()
				out.ReleaseGraph()
			}()
		}
		x.Close()
	}

	zero04 := func() *Tensor { return Must(nil, []int{0, 4}, true) }
	zero20 := func() *Tensor { return Must(nil, []int{2, 0}, true) }
	v4 := Must([]float32{1, -2, 3, 4}, []int{4}, true)
	defer v4.Close()
	v0 := Must(nil, []int{0}, true)
	defer v0.Close()
	checks := []struct {
		name string
		fn   func() *Tensor
	}{
		{"Softmax0x4", func() *Tensor { return Softmax(zero04(), 1) }},
		{"Softmax2x0Axis0", func() *Tensor { return Softmax(zero20(), 0) }},
		{"LayerNorm0x4", func() *Tensor { return LayerNorm(zero04(), v4, v4, 1e-5) }},
		{"RMSNorm0x4", func() *Tensor { return RMSNormLast(zero04(), v4, 1e-5) }},
		{"BiasGELU0x4", func() *Tensor { return BiasGELU(zero04(), v4) }},
		{"BiasResidual0x4", func() *Tensor { return BiasResidual(zero04(), v4, zero04()) }},
		{"GeGLU0x4", func() *Tensor { return GeGLU(zero04()) }},
		{"MatMul0x4", func() *Tensor { return MatMul(zero04(), Must(robustValues(8, 1), []int{4, 2}, true)) }},
		{"MatMul2x0", func() *Tensor { return MatMul(zero20(), Must(nil, []int{0, 3}, true)) }},
		{"SwiGLU0x4", func() *Tensor {
			return SwiGLUProjection(zero04(), Must(robustValues(12, 2), []int{3, 4}, true), Must(robustValues(12, 3), []int{4, 3}, true), Must(robustValues(12, 4), []int{3, 4}, true))
		}},
		{"BiasGELU2x0", func() *Tensor { return BiasGELU(zero20(), v0) }},
		{"BiasResidual2x0", func() *Tensor { return BiasResidual(zero20(), v0, zero20()) }},
		{"GeGLU2x0", func() *Tensor { return GeGLU(zero20()) }},
		{"Conv1dBatch0", func() *Tensor {
			return Conv1d(Must(nil, []int{0, 3, 2}, true), Must(robustValues(12, 5), []int{2, 2, 3}, true), Must(robustValues(2, 6), []int{2}, true), 1)
		}},
		{"Conv1dTime0", func() *Tensor {
			return Conv1d(Must(nil, []int{2, 0, 2}, true), Must(robustValues(12, 7), []int{2, 2, 3}, true), Must(robustValues(2, 8), []int{2}, true), 1)
		}},
		{"RotaryBatch0", func() *Tensor { return RotaryHalf(Must(nil, []int{0, 2, 3, 4}, true), 10000) }},
		{"RotaryTime0", func() *Tensor { return RotaryHalf(Must(nil, []int{1, 1, 0, 4}, true), 10000) }},
	}
	for _, tc := range checks {
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("%s panicked: %v", tc.name, r)
				}
			}()
			out := tc.fn()
			loss := SumAll(out)
			if err := loss.Backward(); err != nil {
				t.Fatalf("%s backward: %v", tc.name, err)
			}
			loss.ReleaseGraph()
			out.ReleaseGraph()
		}()
	}
}

func TestNaNInfBoundaryCases(t *testing.T) {
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	ninf := float32(math.Inf(-1))
	values := []float32{nan, inf, ninf, 0, float32(math.MaxFloat32), -float32(math.MaxFloat32), 1, -1}
	xTemplate := func() *Tensor { return Must(append([]float32(nil), values...), []int{2, 4}, true) }
	vec4 := func() *Tensor { return Must([]float32{0, inf, -inf, nan}, []int{4}, true) }
	w24 := func(seed int) *Tensor { return Must(robustValues(12, seed), []int{3, 4}, true) }
	w42 := func(seed int) *Tensor { return Must(robustValues(12, seed), []int{4, 3}, true) }
	checks := []struct {
		name string
		fn   func() *Tensor
	}{
		{"Add", func() *Tensor { x := xTemplate(); return Add(x, xTemplate()) }},
		{"Mul", func() *Tensor { x := xTemplate(); return Mul(x, xTemplate()) }},
		{"MatMul", func() *Tensor { return MatMul(xTemplate(), w42(40)) }},
		{"Softmax", func() *Tensor { return Softmax(xTemplate(), 1) }},
		{"LayerNorm", func() *Tensor { return LayerNorm(xTemplate(), vec4(), vec4(), 1e-5) }},
		{"RMSNormLast", func() *Tensor { return RMSNormLast(xTemplate(), vec4(), 1e-5) }},
		{"BiasGELU", func() *Tensor { return BiasGELU(xTemplate(), vec4()) }},
		{"BiasResidual", func() *Tensor { return BiasResidual(xTemplate(), vec4(), xTemplate()) }},
		{"GeGLU", func() *Tensor { return GeGLU(xTemplate()) }},
		{"SwiGLUProjection", func() *Tensor { return SwiGLUProjection(xTemplate(), w24(41), w42(42), w24(43)) }},
		{"Clamp", func() *Tensor { return Clamp(xTemplate(), -0.5, 0.5) }},
		{"LeakyReLU", func() *Tensor { return LeakyReLU(xTemplate(), 0.1) }},
		{"Conv1d", func() *Tensor {
			x := Must([]float32{nan, inf, ninf, 1, 2, 3, 4, 5, 6}, []int{1, 3, 3}, true)
			w := Must(robustValues(6, 44), []int{2, 3, 1}, true)
			b := Must([]float32{nan, inf}, []int{2}, true)
			return Conv1d(x, w, b, 1)
		}},
		{"Conv2d", func() *Tensor {
			x := Must([]float32{nan, inf, ninf, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}, []int{1, 1, 4, 4}, true)
			w := Must(robustValues(9, 45), []int{1, 1, 3, 3}, true)
			b := Must([]float32{inf}, []int{1}, true)
			return Conv2d(x, w, b, Conv2dOptions{})
		}},
	}
	for _, tc := range checks {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("%s panicked: %v", tc.name, r)
				}
			}()
			out := tc.fn()
			if out == nil {
				t.Fatalf("%s returned nil", tc.name)
			}
			_, _ = out.ToHost()
			loss := SumAll(out)
			_ = loss.Backward()
			loss.ReleaseGraph()
			out.ReleaseGraph()
		})
	}
}

func robustCloseModule(m *Module) {
	if m == nil {
		return
	}
	seen := map[*Tensor]bool{}
	var walk func(*Module)
	walk = func(node *Module) {
		if node == nil {
			return
		}
		for _, entries := range [][]Parameter{node.Parameters, node.Buffers} {
			for _, p := range entries {
				if p.Value != nil && !seen[p.Value] {
					seen[p.Value] = true
					p.Value.Close()
				}
			}
		}
		for _, child := range node.Children {
			walk(child.Module)
		}
	}
	walk(m)
}

func robustPrefixedParameters(prefix string, m *Module) []Parameter {
	var out []Parameter
	for _, p := range m.Parameters {
		out = append(out, Parameter{Name: prefix + p.Name, Value: p.Value})
	}
	return out
}

func robustTrainWorker(worker int) error {
	ctx := NewExecutionContext()
	rng := rand.New(rand.NewSource(int64(worker+1)*97 + 11))

	linear, err := NewLinearLayer(3, 3, tensor.CPU, rng)
	if err != nil {
		return err
	}
	defer robustCloseModule(linear.StateModule())
	layerNorm, err := NewLayerNormLayer(3, 1e-5, tensor.CPU)
	if err != nil {
		return err
	}
	defer robustCloseModule(layerNorm.StateModule())
	rmsNorm, err := NewRMSNormLayer(3, 1e-5, tensor.CPU)
	if err != nil {
		return err
	}
	defer robustCloseModule(rmsNorm.StateModule())
	for _, layer := range []interface{ StateModule() *Module }{
		linear, layerNorm, rmsNorm,
	} {
		if err := ctx.BindModule(layer.StateModule()); err != nil {
			return err
		}
	}
	var pipelineParams []Parameter
	pipelineParams = append(pipelineParams, robustPrefixedParameters("linear.", linear.StateModule())...)
	pipelineParams = append(pipelineParams, robustPrefixedParameters("ln.", layerNorm.StateModule())...)
	pipelineParams = append(pipelineParams, robustPrefixedParameters("rms.", rmsNorm.StateModule())...)
	adam := NewAdamW(pipelineParams, 0.01, 0.01)
	defer adam.Close()
	x, err := ctx.New(robustValues(6, worker+50), []int{2, 3}, tensor.CPU, true)
	if err != nil {
		return err
	}
	defer x.Close()

	attention, err := NewMultiheadAttention(4, 2, tensor.CPU)
	if err != nil {
		return err
	}
	defer robustCloseModule(&attention.Module)
	if err := ctx.BindModule(&attention.Module); err != nil {
		return err
	}
	sgd, err := NewSGD(slices.Clone(attention.Parameters), SGDOptions{LR: 0.01, Momentum: 0.9})
	if err != nil {
		return err
	}
	defer sgd.Close()
	q, err := ctx.New(robustValues(24, worker+60), []int{2, 3, 4}, tensor.CPU, true)
	if err != nil {
		return err
	}
	defer q.Close()
	k, err := ctx.New(robustValues(24, worker+61), []int{2, 3, 4}, tensor.CPU, true)
	if err != nil {
		return err
	}
	defer k.Close()
	v, err := ctx.New(robustValues(24, worker+62), []int{2, 3, 4}, tensor.CPU, true)
	if err != nil {
		return err
	}
	defer v.Close()
	rotary, err := ctx.New(robustValues(12, worker+63), []int{1, 2, 3, 2}, tensor.CPU, true)
	if err != nil {
		return err
	}
	defer rotary.Close()

	conv, err := NewConv2dLayer(2, 2, [2]int{2, 2}, Conv2dOptions{}, true, tensor.CPU, rng)
	if err != nil {
		return err
	}
	defer robustCloseModule(conv.StateModule())
	batchNorm, err := NewBatchNormLayer(2, BatchNormLayerOptions{Eps: 1e-5}, tensor.CPU)
	if err != nil {
		return err
	}
	defer batchNorm.Close()
	if err := ctx.BindModule(conv.StateModule()); err != nil {
		return err
	}
	if err := ctx.BindModule(batchNorm.StateModule()); err != nil {
		return err
	}
	var convParams []Parameter
	convParams = append(convParams, robustPrefixedParameters("conv.", conv.StateModule())...)
	convParams = append(convParams, robustPrefixedParameters("bn.", batchNorm.StateModule())...)
	rmsprop := NewRMSprop(convParams, RMSpropOptions{LR: 0.005, Alpha: 0.9, Eps: 1e-8, Momentum: 0.1})
	defer rmsprop.Close()
	cx, err := ctx.New(robustValues(36, worker+70), []int{2, 2, 3, 3}, tensor.CPU, true)
	if err != nil {
		return err
	}
	defer cx.Close()

	for step := 0; step < 4; step++ {
		adam.ZeroGrad()
		x.ZeroGrad()
		h := rmsNorm.Forward(layerNorm.Forward(linear.Forward(x)))
		loss := MeanAll(Mul(h, h))
		if err := loss.Backward(); err != nil {
			loss.ReleaseGraph()
			return fmt.Errorf("pipeline backward: %w", err)
		}
		loss.ReleaseGraph()
		adam.Step()

		sgd.ZeroGrad()
		q.ZeroGrad()
		k.ZeroGrad()
		v.ZeroGrad()
		rotary.ZeroGrad()
		attnOut := attention.Forward(q, k, v, nil)
		attnLoss := MeanAll(Mul(attnOut, attnOut))
		if err := attnLoss.Backward(); err != nil {
			attnLoss.ReleaseGraph()
			return fmt.Errorf("attention backward: %w", err)
		}
		attnLoss.ReleaseGraph()
		attnOut.ReleaseGraph()
		sgd.Step()

		rot := RotaryHalf(rotary, 10000)
		rotLoss := SumAll(rot)
		if err := rotLoss.Backward(); err != nil {
			rotLoss.ReleaseGraph()
			return fmt.Errorf("rotary backward: %w", err)
		}
		rotLoss.ReleaseGraph()
		rot.ReleaseGraph()

		rmsprop.ZeroGrad()
		cx.ZeroGrad()
		bnOut := batchNorm.Forward(conv.Forward(cx))
		convLoss := MeanAll(Mul(bnOut, bnOut))
		if err := convLoss.Backward(); err != nil {
			convLoss.ReleaseGraph()
			return fmt.Errorf("conv backward: %w", err)
		}
		convLoss.ReleaseGraph()
		bnOut.ReleaseGraph()
		rmsprop.Step()
	}
	return nil
}

func TestConcurrentExecutionContextsRace(t *testing.T) {
	const workers = 6
	start := make(chan struct{})
	ready := make(chan struct{}, workers)
	errs := make(chan error, workers)
	var wg sync.WaitGroup
	for worker := 0; worker < workers; worker++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			ready <- struct{}{}
			<-start
			defer func() {
				if r := recover(); r != nil {
					errs <- fmt.Errorf("worker %d panicked: %v", worker, r)
				}
			}()
			if err := robustTrainWorker(worker); err != nil {
				errs <- fmt.Errorf("worker %d: %w", worker, err)
			}
		}(worker)
	}
	for i := 0; i < workers; i++ {
		<-ready
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}
