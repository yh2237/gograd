package autograd

import (
	"math"
	"math/rand"
	"path/filepath"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func rnnTestTensor(t *testing.T, shape []int, seed float64, grad bool) *Tensor {
	t.Helper()
	n := 1
	for _, d := range shape {
		n *= d
	}
	data := make([]float32, n)
	for i := range data {
		data[i] = float32(math.Sin(float64(i+1)*0.731+seed) * 0.8)
	}
	v, err := New(data, shape, tensor.CPU, grad)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func rnnTestValues(t *testing.T, x *Tensor) []float32 {
	t.Helper()
	v, err := x.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func rnnTestOptionalValues(t *testing.T, x *Tensor) []float32 {
	t.Helper()
	if x == nil {
		return nil
	}
	return rnnTestValues(t, x)
}

func rnnTestFloat64(v []float32) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}

func rnnTestClose(t *testing.T, label string, got []float32, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length %d != %d", label, len(got), len(want))
	}
	for i := range got {
		g := float64(got[i])
		if math.IsNaN(g) || math.Abs(g-want[i]) > tol {
			t.Fatalf("%s[%d]: got %.8g, want %.8g", label, i, g, want[i])
		}
	}
}

func rnnTestSame(t *testing.T, label string, a, b []float32) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("%s length %d != %d", label, len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("%s[%d]: %g != %g", label, i, a[i], b[i])
		}
	}
}

func rnnTestMustPanic(t *testing.T, name string, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Fatalf("%s: expected panic", name)
		}
	}()
	fn()
}

func rnnTestAssertClosed(t *testing.T, label string, m *Module) {
	t.Helper()
	for _, p := range m.NamedParameters() {
		if err := p.Value.checkOpen(); err == nil {
			t.Fatalf("%s parameter %s remained open after Close", label, p.Name)
		}
	}
}

func rnnTestRoundTrip(t *testing.T, path string, src, dst *Module) map[string][]float32 {
	t.Helper()
	before := src.StateDict()
	if err := src.SaveSafeTensors(path); err != nil {
		t.Fatal(err)
	}
	if err := dst.LoadSafeTensors(path); err != nil {
		t.Fatal(err)
	}
	after := dst.StateDict()
	if len(before) != len(after) {
		t.Fatalf("state keys %d != %d", len(before), len(after))
	}
	for name, want := range before {
		got, ok := after[name]
		if !ok {
			t.Fatalf("missing loaded state %s", name)
		}
		rnnTestSame(t, name, got, want)
	}
	return before
}

func rnnRefSigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func rnnRefLinear(x []float64, batch, in, out int, w []float32, b []float32) []float64 {
	res := make([]float64, batch*out)
	for n := 0; n < batch; n++ {
		for o := 0; o < out; o++ {
			s := 0.0
			row := o * in
			for k := 0; k < in; k++ {
				s += x[n*in+k] * float64(w[row+k])
			}
			if b != nil {
				s += float64(b[o])
			}
			res[n*out+o] = s
		}
	}
	return res
}

type rnnRefCellParams struct {
	input, hidden int
	wih, whh      []float32
	bih, bhh      []float32
}

func rnnRefGRUParams(t *testing.T, c *GRUCell) rnnRefCellParams {
	t.Helper()
	return rnnRefCellParams{
		input: c.InputSize, hidden: c.HiddenSize,
		wih: rnnTestValues(t, c.WeightIH), whh: rnnTestValues(t, c.WeightHH),
		bih: rnnTestOptionalValues(t, c.BiasIH), bhh: rnnTestOptionalValues(t, c.BiasHH),
	}
}

func rnnRefLSTMParams(t *testing.T, c *LSTMCell) rnnRefCellParams {
	t.Helper()
	return rnnRefCellParams{
		input: c.InputSize, hidden: c.HiddenSize,
		wih: rnnTestValues(t, c.WeightIH), whh: rnnTestValues(t, c.WeightHH),
		bih: rnnTestOptionalValues(t, c.BiasIH), bhh: rnnTestOptionalValues(t, c.BiasHH),
	}
}

func rnnRefGRUStep(x, h []float64, batch int, p rnnRefCellParams) []float64 {
	in, hidden := p.input, p.hidden
	gi := rnnRefLinear(x, batch, in, 3*hidden, p.wih, p.bih)
	gh := rnnRefLinear(h, batch, hidden, 3*hidden, p.whh, p.bhh)
	out := make([]float64, batch*hidden)
	for n := 0; n < batch; n++ {
		gb := n * 3 * hidden
		for j := 0; j < hidden; j++ {
			ir, iz, inGate := gi[gb+j], gi[gb+hidden+j], gi[gb+2*hidden+j]
			hr, hz, hn := gh[gb+j], gh[gb+hidden+j], gh[gb+2*hidden+j]
			r := rnnRefSigmoid(ir + hr)
			z := rnnRefSigmoid(iz + hz)
			candidate := math.Tanh(inGate + r*hn)
			out[n*hidden+j] = (1-z)*candidate + z*h[n*hidden+j]
		}
	}
	return out
}

func rnnRefLSTMStep(x, h, c []float64, batch int, p rnnRefCellParams) ([]float64, []float64) {
	in, hidden := p.input, p.hidden
	gi := rnnRefLinear(x, batch, in, 4*hidden, p.wih, p.bih)
	gh := rnnRefLinear(h, batch, hidden, 4*hidden, p.whh, p.bhh)
	nextH := make([]float64, batch*hidden)
	nextC := make([]float64, batch*hidden)
	for n := 0; n < batch; n++ {
		gb := n * 4 * hidden
		for j := 0; j < hidden; j++ {
			i := rnnRefSigmoid(gi[gb+j] + gh[gb+j])
			f := rnnRefSigmoid(gi[gb+hidden+j] + gh[gb+hidden+j])
			g := math.Tanh(gi[gb+2*hidden+j] + gh[gb+2*hidden+j])
			o := rnnRefSigmoid(gi[gb+3*hidden+j] + gh[gb+3*hidden+j])
			cv := f*c[n*hidden+j] + i*g
			nextC[n*hidden+j] = cv
			nextH[n*hidden+j] = o * math.Tanh(cv)
		}
	}
	return nextH, nextC
}

func rnnRefGRUForward(t *testing.T, g *GRU, x []float32, batch, seq int, h0 []float32) ([]float64, []float64) {
	t.Helper()
	dirs := 1
	if g.Bidirectional {
		dirs = 2
	}
	hidden := g.HiddenSize
	if h0 == nil {
		h0 = make([]float32, g.NumLayers*dirs*batch*hidden)
	}
	cur := rnnTestFloat64(x)
	inputFeat := g.InputSize
	finalH := make([]float64, g.NumLayers*dirs*batch*hidden)
	for l := 0; l < g.NumLayers; l++ {
		nextFeat := hidden * dirs
		next := make([]float64, batch*seq*nextFeat)
		for d := 0; d < dirs; d++ {
			idx := l*dirs + d
			p := rnnRefGRUParams(t, g.cells[l][d])
			h := rnnTestFloat64(h0[idx*batch*hidden : (idx+1)*batch*hidden])
			dirOut := make([]float64, batch*seq*hidden)
			step := func(t int) {
				xt := make([]float64, batch*inputFeat)
				for b := 0; b < batch; b++ {
					src := (b*seq + t) * inputFeat
					copy(xt[b*inputFeat:(b+1)*inputFeat], cur[src:src+inputFeat])
				}
				h = rnnRefGRUStep(xt, h, batch, p)
				for b := 0; b < batch; b++ {
					copy(dirOut[(b*seq+t)*hidden:(b*seq+t+1)*hidden], h[b*hidden:(b+1)*hidden])
				}
			}
			if d == 0 {
				for stepIdx := 0; stepIdx < seq; stepIdx++ {
					step(stepIdx)
				}
			} else {
				for stepIdx := seq - 1; stepIdx >= 0; stepIdx-- {
					step(stepIdx)
				}
			}
			copy(finalH[idx*batch*hidden:(idx+1)*batch*hidden], h)
			for b := 0; b < batch; b++ {
				for t := 0; t < seq; t++ {
					dst := (b*seq+t)*nextFeat + d*hidden
					copy(next[dst:dst+hidden], dirOut[(b*seq+t)*hidden:(b*seq+t+1)*hidden])
				}
			}
		}
		cur = next
		inputFeat = nextFeat
	}
	return cur, finalH
}

func rnnRefLSTMForward(t *testing.T, m *LSTM, x []float32, batch, seq int, h0, c0 []float32) ([]float64, []float64, []float64) {
	t.Helper()
	dirs := 1
	if m.Bidirectional {
		dirs = 2
	}
	hidden := m.HiddenSize
	if h0 == nil {
		h0 = make([]float32, m.NumLayers*dirs*batch*hidden)
	}
	if c0 == nil {
		c0 = make([]float32, m.NumLayers*dirs*batch*hidden)
	}
	cur := rnnTestFloat64(x)
	inputFeat := m.InputSize
	finalH := make([]float64, m.NumLayers*dirs*batch*hidden)
	finalC := make([]float64, m.NumLayers*dirs*batch*hidden)
	for l := 0; l < m.NumLayers; l++ {
		nextFeat := hidden * dirs
		next := make([]float64, batch*seq*nextFeat)
		for d := 0; d < dirs; d++ {
			idx := l*dirs + d
			p := rnnRefLSTMParams(t, m.cells[l][d])
			h := rnnTestFloat64(h0[idx*batch*hidden : (idx+1)*batch*hidden])
			c := rnnTestFloat64(c0[idx*batch*hidden : (idx+1)*batch*hidden])
			dirOut := make([]float64, batch*seq*hidden)
			step := func(t int) {
				xt := make([]float64, batch*inputFeat)
				for b := 0; b < batch; b++ {
					src := (b*seq + t) * inputFeat
					copy(xt[b*inputFeat:(b+1)*inputFeat], cur[src:src+inputFeat])
				}
				h, c = rnnRefLSTMStep(xt, h, c, batch, p)
				for b := 0; b < batch; b++ {
					copy(dirOut[(b*seq+t)*hidden:(b*seq+t+1)*hidden], h[b*hidden:(b+1)*hidden])
				}
			}
			if d == 0 {
				for stepIdx := 0; stepIdx < seq; stepIdx++ {
					step(stepIdx)
				}
			} else {
				for stepIdx := seq - 1; stepIdx >= 0; stepIdx-- {
					step(stepIdx)
				}
			}
			copy(finalH[idx*batch*hidden:(idx+1)*batch*hidden], h)
			copy(finalC[idx*batch*hidden:(idx+1)*batch*hidden], c)
			for b := 0; b < batch; b++ {
				for t := 0; t < seq; t++ {
					dst := (b*seq+t)*nextFeat + d*hidden
					copy(next[dst:dst+hidden], dirOut[(b*seq+t)*hidden:(b*seq+t+1)*hidden])
				}
			}
		}
		cur = next
		inputFeat = nextFeat
	}
	return cur, finalH, finalC
}

func TestGRUCellForwardReference(t *testing.T) {
	cell, err := NewGRUCell(3, 4, true, tensor.CPU, rand.New(rand.NewSource(7)))
	if err != nil {
		t.Fatal(err)
	}
	defer cell.Close()
	x := rnnTestTensor(t, []int{2, 3}, 0.2, false)
	defer x.Close()
	h := rnnTestTensor(t, []int{2, 4}, 0.7, false)
	defer h.Close()
	xv, hv := rnnTestValues(t, x), rnnTestValues(t, h)
	x64, h64 := rnnTestFloat64(xv), rnnTestFloat64(hv)
	p := rnnRefGRUParams(t, cell)

	y := cell.Forward(x, h)
	defer y.ReleaseGraph()
	if len(y.Shape) != 2 || y.Shape[0] != 2 || y.Shape[1] != 4 {
		t.Fatalf("GRUCell output shape %v", y.Shape)
	}
	rnnTestClose(t, "GRUCell", rnnTestValues(t, y), rnnRefGRUStep(x64, h64, 2, p), 2e-5)

	yn := cell.Forward(x, nil)
	defer yn.ReleaseGraph()
	rnnTestClose(t, "GRUCell nil h", rnnTestValues(t, yn), rnnRefGRUStep(x64, make([]float64, 2*4), 2, p), 2e-5)

	noBias, err := NewGRUCell(3, 4, false, tensor.CPU, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer noBias.Close()
	if noBias.BiasIH != nil || noBias.BiasHH != nil || len(noBias.Module.Parameters) != 2 {
		t.Fatal("GRUCell bias=false created bias parameters")
	}
	ynb := noBias.Forward(x, h)
	defer ynb.ReleaseGraph()
	rnnTestClose(t, "GRUCell no bias", rnnTestValues(t, ynb), rnnRefGRUStep(x64, h64, 2, rnnRefGRUParams(t, noBias)), 2e-5)
}

func TestLSTMCellForwardReference(t *testing.T) {
	cell, err := NewLSTMCell(3, 4, true, tensor.CPU, rand.New(rand.NewSource(8)))
	if err != nil {
		t.Fatal(err)
	}
	defer cell.Close()
	x := rnnTestTensor(t, []int{2, 3}, 0.3, false)
	defer x.Close()
	h := rnnTestTensor(t, []int{2, 4}, 0.6, false)
	defer h.Close()
	c := rnnTestTensor(t, []int{2, 4}, 0.9, false)
	defer c.Close()
	xv, hv, cv := rnnTestValues(t, x), rnnTestValues(t, h), rnnTestValues(t, c)
	x64, h64, c64 := rnnTestFloat64(xv), rnnTestFloat64(hv), rnnTestFloat64(cv)
	p := rnnRefLSTMParams(t, cell)
	zeros := make([]float64, 2*4)

	nh, nc := cell.Forward(x, h, c)
	defer nh.ReleaseGraph()
	defer nc.ReleaseGraph()
	wantH, wantC := rnnRefLSTMStep(x64, h64, c64, 2, p)
	rnnTestClose(t, "LSTMCell h", rnnTestValues(t, nh), wantH, 2e-5)
	rnnTestClose(t, "LSTMCell c", rnnTestValues(t, nc), wantC, 2e-5)

	nh, nc = cell.Forward(x, nil, nil)
	defer nh.ReleaseGraph()
	defer nc.ReleaseGraph()
	wantH, wantC = rnnRefLSTMStep(x64, zeros, zeros, 2, p)
	rnnTestClose(t, "LSTMCell nil hc h", rnnTestValues(t, nh), wantH, 2e-5)
	rnnTestClose(t, "LSTMCell nil hc c", rnnTestValues(t, nc), wantC, 2e-5)

	nh, nc = cell.Forward(x, nil, c)
	defer nh.ReleaseGraph()
	defer nc.ReleaseGraph()
	wantH, wantC = rnnRefLSTMStep(x64, zeros, c64, 2, p)
	rnnTestClose(t, "LSTMCell nil h h", rnnTestValues(t, nh), wantH, 2e-5)
	rnnTestClose(t, "LSTMCell nil h c", rnnTestValues(t, nc), wantC, 2e-5)

	nh, nc = cell.Forward(x, h, nil)
	defer nh.ReleaseGraph()
	defer nc.ReleaseGraph()
	wantH, wantC = rnnRefLSTMStep(x64, h64, zeros, 2, p)
	rnnTestClose(t, "LSTMCell nil c h", rnnTestValues(t, nh), wantH, 2e-5)
	rnnTestClose(t, "LSTMCell nil c c", rnnTestValues(t, nc), wantC, 2e-5)

	noBias, err := NewLSTMCell(3, 4, false, tensor.CPU, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer noBias.Close()
	if noBias.BiasIH != nil || noBias.BiasHH != nil || len(noBias.Module.Parameters) != 2 {
		t.Fatal("LSTMCell bias=false created bias parameters")
	}
	nh, nc = noBias.Forward(x, h, c)
	defer nh.ReleaseGraph()
	defer nc.ReleaseGraph()
	wantH, wantC = rnnRefLSTMStep(x64, h64, c64, 2, rnnRefLSTMParams(t, noBias))
	rnnTestClose(t, "LSTMCell no bias h", rnnTestValues(t, nh), wantH, 2e-5)
	rnnTestClose(t, "LSTMCell no bias c", rnnTestValues(t, nc), wantC, 2e-5)
}

func TestGRUForwardReference(t *testing.T) {
	const batch, seq, inputSize, hiddenSize = 2, 3, 3, 2
	cases := []struct {
		name string
		opts RNNOptions
		h0   bool
	}{
		{"one_layer_nil_h0", RNNOptions{NumLayers: 1}, false},
		{"one_layer_explicit_h0", RNNOptions{NumLayers: 1}, true},
		{"two_layer", RNNOptions{NumLayers: 2}, true},
		{"bidirectional", RNNOptions{NumLayers: 1, Bidirectional: true}, true},
		{"two_layer_bidirectional_nil_h0", RNNOptions{NumLayers: 2, Bidirectional: true}, false},
		{"no_bias", RNNOptions{NumLayers: 2, NoBias: true}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g, err := NewGRU(inputSize, hiddenSize, tc.opts, tensor.CPU, rand.New(rand.NewSource(11)))
			if err != nil {
				t.Fatal(err)
			}
			defer g.Close()
			x := rnnTestTensor(t, []int{batch, seq, inputSize}, 0.15, false)
			defer x.Close()
			dirs := 1
			if tc.opts.Bidirectional {
				dirs = 2
			}
			layers := tc.opts.NumLayers
			if layers == 0 {
				layers = 1
			}
			var h0 *Tensor
			var h0vals []float32
			if tc.h0 {
				h0 = rnnTestTensor(t, []int{layers * dirs, batch, hiddenSize}, 0.55, false)
				defer h0.Close()
				h0vals = rnnTestValues(t, h0)
			}
			out, hn := g.Forward(x, h0)
			defer out.ReleaseGraph()
			defer hn.ReleaseGraph()
			if len(out.Shape) != 3 || out.Shape[0] != batch || out.Shape[1] != seq || out.Shape[2] != hiddenSize*dirs {
				t.Fatalf("GRU output shape %v", out.Shape)
			}
			if len(hn.Shape) != 3 || hn.Shape[0] != layers*dirs || hn.Shape[1] != batch || hn.Shape[2] != hiddenSize {
				t.Fatalf("GRU hn shape %v", hn.Shape)
			}
			wantOut, wantHn := rnnRefGRUForward(t, g, rnnTestValues(t, x), batch, seq, h0vals)
			rnnTestClose(t, "GRU output", rnnTestValues(t, out), wantOut, 1e-4)
			rnnTestClose(t, "GRU hn", rnnTestValues(t, hn), wantHn, 1e-4)
		})
	}
}

func TestLSTMForwardReference(t *testing.T) {
	const batch, seq, inputSize, hiddenSize = 2, 3, 3, 2
	cases := []struct {
		name   string
		opts   RNNOptions
		states bool
	}{
		{"one_layer_nil_states", RNNOptions{NumLayers: 1}, false},
		{"one_layer_explicit_states", RNNOptions{NumLayers: 1}, true},
		{"two_layer", RNNOptions{NumLayers: 2}, true},
		{"bidirectional", RNNOptions{NumLayers: 1, Bidirectional: true}, true},
		{"two_layer_bidirectional_nil_states", RNNOptions{NumLayers: 2, Bidirectional: true}, false},
		{"no_bias", RNNOptions{NumLayers: 2, NoBias: true}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m, err := NewLSTM(inputSize, hiddenSize, tc.opts, tensor.CPU, rand.New(rand.NewSource(13)))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			x := rnnTestTensor(t, []int{batch, seq, inputSize}, 0.25, false)
			defer x.Close()
			dirs := 1
			if tc.opts.Bidirectional {
				dirs = 2
			}
			layers := tc.opts.NumLayers
			if layers == 0 {
				layers = 1
			}
			var h0, c0 *Tensor
			var h0vals, c0vals []float32
			if tc.states {
				h0 = rnnTestTensor(t, []int{layers * dirs, batch, hiddenSize}, 0.45, false)
				c0 = rnnTestTensor(t, []int{layers * dirs, batch, hiddenSize}, 0.85, false)
				defer h0.Close()
				defer c0.Close()
				h0vals = rnnTestValues(t, h0)
				c0vals = rnnTestValues(t, c0)
			}
			out, hn, cn := m.Forward(x, h0, c0)
			defer out.ReleaseGraph()
			defer hn.ReleaseGraph()
			defer cn.ReleaseGraph()
			if len(out.Shape) != 3 || out.Shape[0] != batch || out.Shape[1] != seq || out.Shape[2] != hiddenSize*dirs {
				t.Fatalf("LSTM output shape %v", out.Shape)
			}
			if len(hn.Shape) != 3 || hn.Shape[0] != layers*dirs || hn.Shape[1] != batch || hn.Shape[2] != hiddenSize {
				t.Fatalf("LSTM hn shape %v", hn.Shape)
			}
			if len(cn.Shape) != 3 || cn.Shape[0] != layers*dirs || cn.Shape[1] != batch || cn.Shape[2] != hiddenSize {
				t.Fatalf("LSTM cn shape %v", cn.Shape)
			}
			wantOut, wantHn, wantCn := rnnRefLSTMForward(t, m, rnnTestValues(t, x), batch, seq, h0vals, c0vals)
			rnnTestClose(t, "LSTM output", rnnTestValues(t, out), wantOut, 1e-4)
			rnnTestClose(t, "LSTM hn", rnnTestValues(t, hn), wantHn, 1e-4)
			rnnTestClose(t, "LSTM cn", rnnTestValues(t, cn), wantCn, 1e-4)
		})
	}
}

func TestRNNGradCheck(t *testing.T) {
	t.Run("GRUCell", func(t *testing.T) {
		cell, err := NewGRUCell(3, 2, true, tensor.CPU, rand.New(rand.NewSource(5)))
		if err != nil {
			t.Fatal(err)
		}
		defer cell.Close()
		x := rnnTestTensor(t, []int{2, 3}, 0.1, true)
		h := rnnTestTensor(t, []int{2, 2}, 0.4, true)
		up := rnnTestTensor(t, []int{2, 2}, 0.9, false)
		defer x.Close()
		defer h.Close()
		defer up.Close()
		inputs := []*Tensor{x, h, cell.WeightIH, cell.WeightHH, cell.BiasIH, cell.BiasHH}
		err = GradCheck(func(in ...*Tensor) *Tensor {
			return SumAll(Mul(cell.Forward(in[0], in[1]), up))
		}, inputs, 1e-3, 1e-2, 1e-2)
		if err != nil {
			t.Fatalf("GRUCell GradCheck: %v", err)
		}
	})

	t.Run("LSTMCell", func(t *testing.T) {
		cell, err := NewLSTMCell(3, 2, true, tensor.CPU, rand.New(rand.NewSource(6)))
		if err != nil {
			t.Fatal(err)
		}
		defer cell.Close()
		x := rnnTestTensor(t, []int{2, 3}, 0.2, true)
		h := rnnTestTensor(t, []int{2, 2}, 0.5, true)
		c := rnnTestTensor(t, []int{2, 2}, 0.7, true)
		upH := rnnTestTensor(t, []int{2, 2}, 0.35, false)
		upC := rnnTestTensor(t, []int{2, 2}, 0.85, false)
		defer x.Close()
		defer h.Close()
		defer c.Close()
		defer upH.Close()
		defer upC.Close()
		inputs := []*Tensor{x, h, c, cell.WeightIH, cell.WeightHH, cell.BiasIH, cell.BiasHH}
		err = GradCheck(func(in ...*Tensor) *Tensor {
			nh, nc := cell.Forward(in[0], in[1], in[2])
			return Add(SumAll(Mul(nh, upH)), SumAll(Mul(nc, upC)))
		}, inputs, 1e-3, 1e-2, 1e-2)
		if err != nil {
			t.Fatalf("LSTMCell GradCheck: %v", err)
		}
	})

	t.Run("GRU", func(t *testing.T) {
		g, err := NewGRU(2, 1, RNNOptions{NumLayers: 2, Bidirectional: true}, tensor.CPU, rand.New(rand.NewSource(7)))
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		x := rnnTestTensor(t, []int{1, 2, 2}, 0.15, true)
		h0 := rnnTestTensor(t, []int{4, 1, 1}, 0.45, true)
		upOut := rnnTestTensor(t, []int{1, 2, 2}, 0.65, false)
		upH := rnnTestTensor(t, []int{4, 1, 1}, 0.85, false)
		defer x.Close()
		defer h0.Close()
		defer upOut.Close()
		defer upH.Close()
		params := g.StateModule().NamedParameters()
		inputs := []*Tensor{x, h0}
		for _, p := range params {
			inputs = append(inputs, p.Value)
		}
		err = GradCheck(func(in ...*Tensor) *Tensor {
			out, hn := g.Forward(in[0], in[1])
			return Add(SumAll(Mul(out, upOut)), SumAll(Mul(hn, upH)))
		}, inputs, 1e-3, 1e-2, 1e-2)
		if err != nil {
			t.Fatalf("GRU GradCheck: %v", err)
		}
	})

	t.Run("LSTM", func(t *testing.T) {
		m, err := NewLSTM(2, 1, RNNOptions{NumLayers: 2, Bidirectional: true}, tensor.CPU, rand.New(rand.NewSource(8)))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		x := rnnTestTensor(t, []int{1, 2, 2}, 0.25, true)
		h0 := rnnTestTensor(t, []int{4, 1, 1}, 0.45, true)
		c0 := rnnTestTensor(t, []int{4, 1, 1}, 0.65, true)
		upOut := rnnTestTensor(t, []int{1, 2, 2}, 0.75, false)
		upH := rnnTestTensor(t, []int{4, 1, 1}, 0.85, false)
		upC := rnnTestTensor(t, []int{4, 1, 1}, 0.95, false)
		defer x.Close()
		defer h0.Close()
		defer c0.Close()
		defer upOut.Close()
		defer upH.Close()
		defer upC.Close()
		params := m.StateModule().NamedParameters()
		inputs := []*Tensor{x, h0, c0}
		for _, p := range params {
			inputs = append(inputs, p.Value)
		}
		err = GradCheck(func(in ...*Tensor) *Tensor {
			out, hn, cn := m.Forward(in[0], in[1], in[2])
			return Add(Add(SumAll(Mul(out, upOut)), SumAll(Mul(hn, upH))), SumAll(Mul(cn, upC)))
		}, inputs, 1e-3, 1e-2, 1e-2)
		if err != nil {
			t.Fatalf("LSTM GradCheck: %v", err)
		}
	})
}

func TestRNNStateDictAndClose(t *testing.T) {
	dir := t.TempDir()
	t.Run("GRUCell", func(t *testing.T) {
		src, err := NewGRUCell(3, 2, true, tensor.CPU, rand.New(rand.NewSource(21)))
		if err != nil {
			t.Fatal(err)
		}
		dst, err := NewGRUCell(3, 2, true, tensor.CPU, rand.New(rand.NewSource(22)))
		if err != nil {
			t.Fatal(err)
		}
		state := rnnTestRoundTrip(t, filepath.Join(dir, "grucell.safetensors"), src.StateModule(), dst.StateModule())
		for _, name := range []string{"weight_ih", "weight_hh", "bias_ih", "bias_hh"} {
			if _, ok := state[name]; !ok {
				t.Fatalf("GRUCell missing parameter %s", name)
			}
		}
		if src.StateModule().Parameters[0].Value.Shape[0] != 6 || src.StateModule().Parameters[0].Value.Shape[1] != 3 {
			t.Fatal("GRUCell weight_ih shape mismatch")
		}
		x := rnnTestTensor(t, []int{2, 3}, 0.1, false)
		h := rnnTestTensor(t, []int{2, 2}, 0.3, false)
		defer x.Close()
		defer h.Close()
		a, b := src.Forward(x, h), dst.Forward(x, h)
		rnnTestSame(t, "GRUCell forward", rnnTestValues(t, a), rnnTestValues(t, b))
		a.ReleaseGraph()
		b.ReleaseGraph()
		src.Close()
		dst.Close()
		rnnTestAssertClosed(t, "GRUCell src", src.StateModule())
		rnnTestAssertClosed(t, "GRUCell dst", dst.StateModule())
		src.Close()
		dst.Close()
	})

	t.Run("LSTMCell", func(t *testing.T) {
		src, err := NewLSTMCell(3, 2, true, tensor.CPU, rand.New(rand.NewSource(23)))
		if err != nil {
			t.Fatal(err)
		}
		dst, err := NewLSTMCell(3, 2, true, tensor.CPU, rand.New(rand.NewSource(24)))
		if err != nil {
			t.Fatal(err)
		}
		state := rnnTestRoundTrip(t, filepath.Join(dir, "lstmcell.safetensors"), src.StateModule(), dst.StateModule())
		for _, name := range []string{"weight_ih", "weight_hh", "bias_ih", "bias_hh"} {
			if _, ok := state[name]; !ok {
				t.Fatalf("LSTMCell missing parameter %s", name)
			}
		}
		if src.StateModule().Parameters[0].Value.Shape[0] != 8 || src.StateModule().Parameters[0].Value.Shape[1] != 3 {
			t.Fatal("LSTMCell weight_ih shape mismatch")
		}
		x := rnnTestTensor(t, []int{2, 3}, 0.1, false)
		h := rnnTestTensor(t, []int{2, 2}, 0.3, false)
		c := rnnTestTensor(t, []int{2, 2}, 0.5, false)
		defer x.Close()
		defer h.Close()
		defer c.Close()
		ah, ac := src.Forward(x, h, c)
		bh, bc := dst.Forward(x, h, c)
		rnnTestSame(t, "LSTMCell h", rnnTestValues(t, ah), rnnTestValues(t, bh))
		rnnTestSame(t, "LSTMCell c", rnnTestValues(t, ac), rnnTestValues(t, bc))
		ah.ReleaseGraph()
		ac.ReleaseGraph()
		bh.ReleaseGraph()
		bc.ReleaseGraph()
		src.Close()
		dst.Close()
		rnnTestAssertClosed(t, "LSTMCell src", src.StateModule())
		rnnTestAssertClosed(t, "LSTMCell dst", dst.StateModule())
		src.Close()
		dst.Close()
	})

	t.Run("GRU", func(t *testing.T) {
		opts := RNNOptions{NumLayers: 2, Bidirectional: true}
		src, err := NewGRU(3, 2, opts, tensor.CPU, rand.New(rand.NewSource(25)))
		if err != nil {
			t.Fatal(err)
		}
		dst, err := NewGRU(3, 2, opts, tensor.CPU, rand.New(rand.NewSource(26)))
		if err != nil {
			t.Fatal(err)
		}
		state := rnnTestRoundTrip(t, filepath.Join(dir, "gru.safetensors"), src.StateModule(), dst.StateModule())
		if len(state) != 16 {
			t.Fatalf("GRU state entries %d, want 16", len(state))
		}
		for _, name := range []string{"layer_0.weight_ih", "layer_0_reverse.bias_hh", "layer_1.weight_hh", "layer_1_reverse.bias_ih"} {
			if _, ok := state[name]; !ok {
				t.Fatalf("GRU missing parameter %s", name)
			}
		}
		x := rnnTestTensor(t, []int{2, 3, 3}, 0.2, false)
		defer x.Close()
		ao, ah := src.Forward(x, nil)
		bo, bh := dst.Forward(x, nil)
		rnnTestSame(t, "GRU output", rnnTestValues(t, ao), rnnTestValues(t, bo))
		rnnTestSame(t, "GRU hn", rnnTestValues(t, ah), rnnTestValues(t, bh))
		ao.ReleaseGraph()
		ah.ReleaseGraph()
		bo.ReleaseGraph()
		bh.ReleaseGraph()
		src.Close()
		dst.Close()
		rnnTestAssertClosed(t, "GRU src", src.StateModule())
		rnnTestAssertClosed(t, "GRU dst", dst.StateModule())
		src.Close()
		dst.Close()
	})

	t.Run("LSTM", func(t *testing.T) {
		opts := RNNOptions{NumLayers: 2, Bidirectional: true}
		src, err := NewLSTM(3, 2, opts, tensor.CPU, rand.New(rand.NewSource(27)))
		if err != nil {
			t.Fatal(err)
		}
		dst, err := NewLSTM(3, 2, opts, tensor.CPU, rand.New(rand.NewSource(28)))
		if err != nil {
			t.Fatal(err)
		}
		state := rnnTestRoundTrip(t, filepath.Join(dir, "lstm.safetensors"), src.StateModule(), dst.StateModule())
		if len(state) != 16 {
			t.Fatalf("LSTM state entries %d, want 16", len(state))
		}
		for _, name := range []string{"layer_0.weight_ih", "layer_0_reverse.bias_hh", "layer_1.weight_hh", "layer_1_reverse.bias_ih"} {
			if _, ok := state[name]; !ok {
				t.Fatalf("LSTM missing parameter %s", name)
			}
		}
		x := rnnTestTensor(t, []int{2, 3, 3}, 0.3, false)
		h0 := rnnTestTensor(t, []int{4, 2, 2}, 0.5, false)
		c0 := rnnTestTensor(t, []int{4, 2, 2}, 0.7, false)
		defer x.Close()
		defer h0.Close()
		defer c0.Close()
		ao, ah, ac := src.Forward(x, h0, c0)
		bo, bh, bc := dst.Forward(x, h0, c0)
		rnnTestSame(t, "LSTM output", rnnTestValues(t, ao), rnnTestValues(t, bo))
		rnnTestSame(t, "LSTM hn", rnnTestValues(t, ah), rnnTestValues(t, bh))
		rnnTestSame(t, "LSTM cn", rnnTestValues(t, ac), rnnTestValues(t, bc))
		ao.ReleaseGraph()
		ah.ReleaseGraph()
		ac.ReleaseGraph()
		bo.ReleaseGraph()
		bh.ReleaseGraph()
		bc.ReleaseGraph()
		src.Close()
		dst.Close()
		rnnTestAssertClosed(t, "LSTM src", src.StateModule())
		rnnTestAssertClosed(t, "LSTM dst", dst.StateModule())
		src.Close()
		dst.Close()
	})

	t.Run("NoBias", func(t *testing.T) {
		opts := RNNOptions{NumLayers: 2, NoBias: true}
		g, err := NewGRU(2, 1, opts, tensor.CPU, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		gruState := g.StateDict()
		if len(gruState) != 4 {
			t.Fatalf("no-bias GRU state entries %d, want 4", len(gruState))
		}
		for name := range gruState {
			if len(name) > 6 && name[len(name)-6:] == ".bias_ih" || len(name) > 7 && name[len(name)-7:] == ".bias_hh" {
				t.Fatalf("no-bias GRU contains %s", name)
			}
		}
		m, err := NewLSTM(2, 1, opts, tensor.CPU, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		lstmState := m.StateDict()
		if len(lstmState) != 4 {
			t.Fatalf("no-bias LSTM state entries %d, want 4", len(lstmState))
		}
		for name := range lstmState {
			if len(name) > 6 && name[len(name)-6:] == ".bias_ih" || len(name) > 7 && name[len(name)-7:] == ".bias_hh" {
				t.Fatalf("no-bias LSTM contains %s", name)
			}
		}
	})
}

func TestRNNValidation(t *testing.T) {
	rng := func() *rand.Rand { return rand.New(rand.NewSource(1)) }
	for _, tc := range []struct {
		name string
		fn   func() error
	}{
		{"GRUCell input 0", func() error { _, err := NewGRUCell(0, 2, true, tensor.CPU, rng()); return err }},
		{"GRUCell hidden 0", func() error { _, err := NewGRUCell(2, 0, true, tensor.CPU, rng()); return err }},
		{"GRUCell negative", func() error { _, err := NewGRUCell(-1, 2, true, tensor.CPU, rng()); return err }},
		{"LSTMCell input 0", func() error { _, err := NewLSTMCell(0, 2, true, tensor.CPU, rng()); return err }},
		{"LSTMCell hidden 0", func() error { _, err := NewLSTMCell(2, 0, true, tensor.CPU, rng()); return err }},
		{"LSTMCell negative", func() error { _, err := NewLSTMCell(-1, 2, true, tensor.CPU, rng()); return err }},
		{"GRU input 0", func() error { _, err := NewGRU(0, 2, RNNOptions{}, tensor.CPU, rng()); return err }},
		{"GRU hidden 0", func() error { _, err := NewGRU(2, 0, RNNOptions{}, tensor.CPU, rng()); return err }},
		{"GRU negative layers", func() error { _, err := NewGRU(2, 2, RNNOptions{NumLayers: -1}, tensor.CPU, rng()); return err }},
		{"GRU negative dropout", func() error { _, err := NewGRU(2, 2, RNNOptions{Dropout: -0.1}, tensor.CPU, rng()); return err }},
		{"GRU dropout 1", func() error { _, err := NewGRU(2, 2, RNNOptions{Dropout: 1}, tensor.CPU, rng()); return err }},
		{"LSTM input 0", func() error { _, err := NewLSTM(0, 2, RNNOptions{}, tensor.CPU, rng()); return err }},
		{"LSTM hidden 0", func() error { _, err := NewLSTM(2, 0, RNNOptions{}, tensor.CPU, rng()); return err }},
		{"LSTM negative layers", func() error { _, err := NewLSTM(2, 2, RNNOptions{NumLayers: -1}, tensor.CPU, rng()); return err }},
		{"LSTM negative dropout", func() error { _, err := NewLSTM(2, 2, RNNOptions{Dropout: -0.1}, tensor.CPU, rng()); return err }},
		{"LSTM dropout 1", func() error { _, err := NewLSTM(2, 2, RNNOptions{Dropout: 1}, tensor.CPU, rng()); return err }},
	} {
		if err := tc.fn(); err == nil {
			t.Errorf("%s: expected error", tc.name)
		}
	}

	gc, err := NewGRUCell(3, 2, true, tensor.CPU, rng())
	if err != nil {
		t.Fatal(err)
	}
	defer gc.Close()
	lc, err := NewLSTMCell(3, 2, true, tensor.CPU, rng())
	if err != nil {
		t.Fatal(err)
	}
	defer lc.Close()
	x2 := rnnTestTensor(t, []int{2, 3}, 0.1, false)
	defer x2.Close()
	x2bad := rnnTestTensor(t, []int{2, 4}, 0.1, false)
	defer x2bad.Close()
	x3rank := rnnTestTensor(t, []int{2, 2, 3}, 0.1, false)
	defer x3rank.Close()
	h2 := rnnTestTensor(t, []int{2, 2}, 0.2, false)
	defer h2.Close()
	h2rank := rnnTestTensor(t, []int{2, 2, 1}, 0.2, false)
	defer h2rank.Close()
	h2batch := rnnTestTensor(t, []int{3, 2}, 0.2, false)
	defer h2batch.Close()
	h2hidden := rnnTestTensor(t, []int{2, 1}, 0.2, false)
	defer h2hidden.Close()
	c2 := rnnTestTensor(t, []int{2, 2}, 0.3, false)
	defer c2.Close()

	rnnTestMustPanic(t, "GRUCell x rank", func() { gc.Forward(x3rank, h2) })
	rnnTestMustPanic(t, "GRUCell x feature", func() { gc.Forward(x2bad, h2) })
	rnnTestMustPanic(t, "GRUCell h rank", func() { gc.Forward(x2, h2rank) })
	rnnTestMustPanic(t, "GRUCell h batch", func() { gc.Forward(x2, h2batch) })
	rnnTestMustPanic(t, "GRUCell h hidden", func() { gc.Forward(x2, h2hidden) })
	rnnTestMustPanic(t, "LSTMCell x rank", func() { lc.Forward(x3rank, h2, c2) })
	rnnTestMustPanic(t, "LSTMCell x feature", func() { lc.Forward(x2bad, h2, c2) })
	rnnTestMustPanic(t, "LSTMCell h rank", func() { lc.Forward(x2, h2rank, c2) })
	rnnTestMustPanic(t, "LSTMCell h shape", func() { lc.Forward(x2, h2hidden, c2) })
	rnnTestMustPanic(t, "LSTMCell c shape", func() { lc.Forward(x2, h2, h2batch) })

	x := rnnTestTensor(t, []int{2, 3, 3}, 0.4, false)
	defer x.Close()
	x3dBad := rnnTestTensor(t, []int{2, 3, 4}, 0.4, false)
	defer x3dBad.Close()
	h0 := rnnTestTensor(t, []int{2, 2, 2}, 0.5, false)
	defer h0.Close()
	h0rank := rnnTestTensor(t, []int{2, 2}, 0.5, false)
	defer h0rank.Close()
	h0layers := rnnTestTensor(t, []int{1, 2, 2}, 0.5, false)
	defer h0layers.Close()
	h0batch := rnnTestTensor(t, []int{2, 3, 2}, 0.5, false)
	defer h0batch.Close()
	h0hidden := rnnTestTensor(t, []int{2, 2, 1}, 0.5, false)
	defer h0hidden.Close()

	g, err := NewGRU(3, 2, RNNOptions{NumLayers: 2}, tensor.CPU, rng())
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	rnnTestMustPanic(t, "GRU x rank", func() { g.Forward(x2, nil) })
	rnnTestMustPanic(t, "GRU x feature", func() { g.Forward(x3dBad, nil) })
	rnnTestMustPanic(t, "GRU h0 rank", func() { g.Forward(x, h0rank) })
	rnnTestMustPanic(t, "GRU h0 layers", func() { g.Forward(x, h0layers) })
	rnnTestMustPanic(t, "GRU h0 batch", func() { g.Forward(x, h0batch) })
	rnnTestMustPanic(t, "GRU h0 hidden", func() { g.Forward(x, h0hidden) })

	h0bi := rnnTestTensor(t, []int{2, 2, 2}, 0.5, false)
	defer h0bi.Close()
	c0bi := rnnTestTensor(t, []int{2, 2, 2}, 0.6, false)
	defer c0bi.Close()
	m, err := NewLSTM(3, 2, RNNOptions{NumLayers: 1, Bidirectional: true}, tensor.CPU, rng())
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	rnnTestMustPanic(t, "LSTM x rank", func() { m.Forward(x2, nil, nil) })
	rnnTestMustPanic(t, "LSTM x feature", func() { m.Forward(x3dBad, nil, nil) })
	rnnTestMustPanic(t, "LSTM h0 rank", func() { m.Forward(x, h0rank, nil) })
	rnnTestMustPanic(t, "LSTM h0 layers", func() { m.Forward(x, h0layers, nil) })
	rnnTestMustPanic(t, "LSTM h0 batch", func() { m.Forward(x, h0batch, nil) })
	rnnTestMustPanic(t, "LSTM h0 hidden", func() { m.Forward(x, h0hidden, nil) })
	rnnTestMustPanic(t, "LSTM c0 rank", func() { m.Forward(x, nil, h0rank) })
	rnnTestMustPanic(t, "LSTM c0 layers", func() { m.Forward(x, nil, h0layers) })
	rnnTestMustPanic(t, "LSTM c0 batch", func() { m.Forward(x, nil, h0batch) })
	rnnTestMustPanic(t, "LSTM c0 hidden", func() { m.Forward(x, nil, h0hidden) })
	if out, hn, cn := m.Forward(x, h0bi, c0bi); out == nil || hn == nil || cn == nil {
		t.Fatal("LSTM rejected valid bidirectional states")
	} else {
		out.ReleaseGraph()
		hn.ReleaseGraph()
		cn.ReleaseGraph()
	}
}

func TestRNNDropoutTraining(t *testing.T) {
	x := rnnTestTensor(t, []int{2, 3, 2}, 0.3, false)
	defer x.Close()
	g, err := NewGRU(2, 2, RNNOptions{NumLayers: 2, Dropout: 0.5, DropoutSeed: 42}, tensor.CPU, rand.New(rand.NewSource(9)))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	g0, err := NewGRU(2, 2, RNNOptions{NumLayers: 2}, tensor.CPU, rand.New(rand.NewSource(10)))
	if err != nil {
		t.Fatal(err)
	}
	defer g0.Close()
	if err := g0.StateModule().LoadStateDict(g.StateModule().StateDict()); err != nil {
		t.Fatal(err)
	}

	g.Train(false)
	g0.Train(false)
	eo, eh := g.Forward(x, nil)
	eo0, eh0 := g0.Forward(x, nil)
	rnnTestSame(t, "dropout eval output", rnnTestValues(t, eo), rnnTestValues(t, eo0))
	rnnTestSame(t, "dropout eval hn", rnnTestValues(t, eh), rnnTestValues(t, eh0))
	eo.ReleaseGraph()
	eh.ReleaseGraph()
	eo0.ReleaseGraph()
	eh0.ReleaseGraph()

	g.Train(true)
	g.seed.Store(42)
	to, th := g.Forward(x, nil)
	trainingOut := rnnTestValues(t, to)
	trainingHn := rnnTestValues(t, th)
	g.seed.Store(42)
	to2, th2 := g.Forward(x, nil)
	rnnTestSame(t, "dropout deterministic output", trainingOut, rnnTestValues(t, to2))
	rnnTestSame(t, "dropout deterministic hn", trainingHn, rnnTestValues(t, th2))
	to0, th0 := g0.Forward(x, nil)
	noDrop := rnnTestValues(t, to0)
	if trainingOut[0] == noDrop[0] {
		var differs bool
		for i := range trainingOut {
			if trainingOut[i] != noDrop[i] {
				differs = true
				break
			}
		}
		if !differs {
			t.Fatal("training dropout did not alter GRU output")
		}
	}
	to.ReleaseGraph()
	th.ReleaseGraph()
	to2.ReleaseGraph()
	th2.ReleaseGraph()
	to0.ReleaseGraph()
	th0.ReleaseGraph()
}
