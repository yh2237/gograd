package autograd

import (
	"math"
	"math/rand"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func rnnTestFusedParams(t *testing.T, mod *Module) []*Tensor {
	t.Helper()
	var out []*Tensor
	for _, p := range mod.NamedParameters() {
		out = append(out, p.Value)
	}
	return out
}

func TestRNNFusedCPUCellGradCheck(t *testing.T) {
	t.Run("GRUCell", func(t *testing.T) {
		cell, err := NewGRUCell(3, 2, true, tensor.CPU, rand.New(rand.NewSource(31)))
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
		if err := GradCheck(func(in ...*Tensor) *Tensor {
			return SumAll(Mul(cell.Forward(in[0], in[1]), up))
		}, inputs, 1e-3, 1e-2, 1e-2); err != nil {
			t.Fatalf("GRUCell GradCheck: %v", err)
		}
	})

	t.Run("GRUCellNilH", func(t *testing.T) {
		cell, err := NewGRUCell(3, 2, false, tensor.CPU, rand.New(rand.NewSource(32)))
		if err != nil {
			t.Fatal(err)
		}
		defer cell.Close()
		x := rnnTestTensor(t, []int{2, 3}, 0.2, true)
		up := rnnTestTensor(t, []int{2, 2}, 0.8, false)
		defer x.Close()
		defer up.Close()
		inputs := []*Tensor{x, cell.WeightIH, cell.WeightHH}
		if err := GradCheck(func(in ...*Tensor) *Tensor {
			return SumAll(Mul(cell.Forward(in[0], nil), up))
		}, inputs, 1e-3, 1e-2, 1e-2); err != nil {
			t.Fatalf("GRUCell nil h GradCheck: %v", err)
		}
	})

	t.Run("LSTMCellHOnly", func(t *testing.T) {
		cell, err := NewLSTMCell(3, 2, true, tensor.CPU, rand.New(rand.NewSource(33)))
		if err != nil {
			t.Fatal(err)
		}
		defer cell.Close()
		x := rnnTestTensor(t, []int{2, 3}, 0.1, true)
		h := rnnTestTensor(t, []int{2, 2}, 0.4, true)
		c := rnnTestTensor(t, []int{2, 2}, 0.6, true)
		upH := rnnTestTensor(t, []int{2, 2}, 0.7, false)
		defer x.Close()
		defer h.Close()
		defer c.Close()
		defer upH.Close()
		inputs := []*Tensor{x, h, c, cell.WeightIH, cell.WeightHH, cell.BiasIH, cell.BiasHH}
		if err := GradCheck(func(in ...*Tensor) *Tensor {
			nh, _ := cell.Forward(in[0], in[1], in[2])
			return SumAll(Mul(nh, upH))
		}, inputs, 1e-3, 1e-2, 1e-2); err != nil {
			t.Fatalf("LSTMCell h-only GradCheck: %v", err)
		}
	})

	t.Run("LSTMCellCOnly", func(t *testing.T) {
		cell, err := NewLSTMCell(3, 2, false, tensor.CPU, rand.New(rand.NewSource(34)))
		if err != nil {
			t.Fatal(err)
		}
		defer cell.Close()
		x := rnnTestTensor(t, []int{2, 3}, 0.2, true)
		h := rnnTestTensor(t, []int{2, 2}, 0.5, true)
		c := rnnTestTensor(t, []int{2, 2}, 0.7, true)
		upC := rnnTestTensor(t, []int{2, 2}, 0.6, false)
		defer x.Close()
		defer h.Close()
		defer c.Close()
		defer upC.Close()
		inputs := []*Tensor{x, h, c, cell.WeightIH, cell.WeightHH}
		if err := GradCheck(func(in ...*Tensor) *Tensor {
			_, nc := cell.Forward(in[0], in[1], in[2])
			return SumAll(Mul(nc, upC))
		}, inputs, 1e-3, 1e-2, 1e-2); err != nil {
			t.Fatalf("LSTMCell c-only GradCheck: %v", err)
		}
	})
}

func rnnTestLayerGradCheck(t *testing.T, kind string, opts RNNOptions, lossMode string, states bool) {
	t.Helper()
	const batch, seq, inputSize, hiddenSize = 2, 3, 2, 2
	dirs := 1
	if opts.Bidirectional {
		dirs = 2
	}
	layers := opts.NumLayers
	if layers == 0 {
		layers = 1
	}
	var mod *Module
	var model *GRU
	var lstm *LSTM
	var err error
	if kind == "gru" {
		model, err = NewGRU(inputSize, hiddenSize, opts, tensor.CPU, rand.New(rand.NewSource(41)))
		if err != nil {
			t.Fatal(err)
		}
		defer model.Close()
		mod = model.StateModule()
	} else {
		lstm, err = NewLSTM(inputSize, hiddenSize, opts, tensor.CPU, rand.New(rand.NewSource(42)))
		if err != nil {
			t.Fatal(err)
		}
		defer lstm.Close()
		mod = lstm.StateModule()
	}
	x := rnnTestTensor(t, []int{batch, seq, inputSize}, 0.15, true)
	defer x.Close()
	var h0, c0 *Tensor
	if states {
		h0 = rnnTestTensor(t, []int{layers * dirs, batch, hiddenSize}, 0.45, true)
		defer h0.Close()
		if kind == "lstm" {
			c0 = rnnTestTensor(t, []int{layers * dirs, batch, hiddenSize}, 0.65, true)
			defer c0.Close()
		}
	}
	upOut := rnnTestTensor(t, []int{batch, seq, hiddenSize * dirs}, 0.75, false)
	upH := rnnTestTensor(t, []int{layers * dirs, batch, hiddenSize}, 0.85, false)
	upC := rnnTestTensor(t, []int{layers * dirs, batch, hiddenSize}, 0.95, false)
	defer upOut.Close()
	defer upH.Close()
	defer upC.Close()
	inputs := []*Tensor{x}
	if states {
		inputs = append(inputs, h0)
		if kind == "lstm" {
			inputs = append(inputs, c0)
		}
	}
	inputs = append(inputs, rnnTestFusedParams(t, mod)...)
	fn := func(in ...*Tensor) *Tensor {
		ix := 1
		var ih0, ic0 *Tensor
		if states {
			ih0 = in[ix]
			ix++
			if kind == "lstm" {
				ic0 = in[ix]
				ix++
			}
		}
		if kind == "gru" {
			if opts.Dropout > 0 {
				model.seed.Store(opts.DropoutSeed)
			}
			out, hn := model.Forward(in[0], ih0)
			switch lossMode {
			case "out":
				return SumAll(Mul(out, upOut))
			case "hn":
				return SumAll(Mul(hn, upH))
			case "hn+out":
				return Add(SumAll(Mul(out, upOut)), SumAll(Mul(hn, upH)))
			default:
				return Add(SumAll(Mul(out, upOut)), SumAll(Mul(hn, upH)))
			}
		}
		if opts.Dropout > 0 {
			lstm.seed.Store(opts.DropoutSeed)
		}
		out, hn, cn := lstm.Forward(in[0], ih0, ic0)
		switch lossMode {
		case "out":
			return SumAll(Mul(out, upOut))
		case "hn":
			return SumAll(Mul(hn, upH))
		case "cn":
			return SumAll(Mul(cn, upC))
		case "hn+cn":
			return Add(SumAll(Mul(hn, upH)), SumAll(Mul(cn, upC)))
		default:
			return Add(Add(SumAll(Mul(out, upOut)), SumAll(Mul(hn, upH))), SumAll(Mul(cn, upC)))
		}
	}
	if err := GradCheck(fn, inputs, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("%s %+v %s states=%v: %v", kind, opts, lossMode, states, err)
	}
}

func TestRNNFusedCPULayerGradCheck(t *testing.T) {
	gruCases := []struct {
		name  string
		opts  RNNOptions
		loss  string
		state bool
	}{
		{"out", RNNOptions{}, "out", true},
		{"hn", RNNOptions{}, "hn", true},
		{"combined", RNNOptions{}, "combined", true},
		{"nil_state", RNNOptions{}, "combined", false},
		{"no_bias", RNNOptions{NumLayers: 2, NoBias: true}, "combined", true},
		{"bidirectional", RNNOptions{NumLayers: 1, Bidirectional: true}, "combined", true},
		{"two_layer_bidirectional", RNNOptions{NumLayers: 2, Bidirectional: true}, "out", true},
		{"dropout", RNNOptions{NumLayers: 2, Dropout: 0.25, DropoutSeed: 9}, "combined", true},
	}
	for _, tc := range gruCases {
		t.Run("GRU/"+tc.name, func(t *testing.T) {
			rnnTestLayerGradCheck(t, "gru", tc.opts, tc.loss, tc.state)
		})
	}
	lstmCases := []struct {
		name  string
		opts  RNNOptions
		loss  string
		state bool
	}{
		{"out", RNNOptions{}, "out", true},
		{"hn", RNNOptions{}, "hn", true},
		{"cn", RNNOptions{}, "cn", true},
		{"hn+cn", RNNOptions{}, "hn+cn", true},
		{"combined", RNNOptions{}, "combined", true},
		{"nil_state", RNNOptions{}, "combined", false},
		{"no_bias", RNNOptions{NumLayers: 2, NoBias: true}, "combined", true},
		{"bidirectional", RNNOptions{NumLayers: 1, Bidirectional: true}, "combined", true},
		{"two_layer_bidirectional", RNNOptions{NumLayers: 2, Bidirectional: true}, "hn+cn", true},
		{"dropout", RNNOptions{NumLayers: 2, Dropout: 0.25, DropoutSeed: 11}, "combined", true},
	}
	for _, tc := range lstmCases {
		t.Run("LSTM/"+tc.name, func(t *testing.T) {
			rnnTestLayerGradCheck(t, "lstm", tc.opts, tc.loss, tc.state)
		})
	}
}

func rnnTestCheckRetainGraph(t *testing.T, label string, loss *Tensor, inputs []*Tensor) {
	t.Helper()
	if err := loss.BackwardWithOptions(BackwardOptions{RetainGraph: true}); err != nil {
		t.Fatalf("%s first backward: %v", label, err)
	}
	first := make([][]float32, len(inputs))
	for i, in := range inputs {
		if in.Grad == nil {
			t.Fatalf("%s input %d missing grad", label, i)
		}
		first[i] = append([]float32(nil), in.Grad...)
	}
	if err := loss.BackwardWithOptions(BackwardOptions{RetainGraph: true}); err != nil {
		t.Fatalf("%s second backward: %v", label, err)
	}
	for i, in := range inputs {
		if in.Grad == nil {
			t.Fatalf("%s input %d missing second grad", label, i)
		}
		for j := range first[i] {
			want := 2 * first[i][j]
			got := in.Grad[j]
			tol := 1e-4 + 1e-4*math.Abs(float64(want))
			if math.Abs(float64(got-want)) > tol {
				t.Fatalf("%s input %d grad[%d]: got %g want %g", label, i, j, got, want)
			}
		}
	}
	loss.ReleaseGraph()
}

func TestRNNFusedCPURetainGraph(t *testing.T) {
	t.Run("GRULayer", func(t *testing.T) {
		g, err := NewGRU(2, 2, RNNOptions{NumLayers: 2, Bidirectional: true}, tensor.CPU, rand.New(rand.NewSource(51)))
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		x := rnnTestTensor(t, []int{2, 2, 2}, 0.15, true)
		h0 := rnnTestTensor(t, []int{4, 2, 2}, 0.45, true)
		upO := rnnTestTensor(t, []int{2, 2, 4}, 0.75, false)
		upH := rnnTestTensor(t, []int{4, 2, 2}, 0.85, false)
		defer x.Close()
		defer h0.Close()
		defer upO.Close()
		defer upH.Close()
		out, hn := g.Forward(x, h0)
		loss := Add(SumAll(Mul(out, upO)), SumAll(Mul(hn, upH)))
		inputs := append([]*Tensor{x, h0}, rnnTestFusedParams(t, g.StateModule())...)
		rnnTestCheckRetainGraph(t, "GRU", loss, inputs)
	})

	t.Run("LSTMLayer", func(t *testing.T) {
		m, err := NewLSTM(2, 2, RNNOptions{NumLayers: 2, Bidirectional: true}, tensor.CPU, rand.New(rand.NewSource(52)))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		x := rnnTestTensor(t, []int{2, 2, 2}, 0.25, true)
		h0 := rnnTestTensor(t, []int{4, 2, 2}, 0.45, true)
		c0 := rnnTestTensor(t, []int{4, 2, 2}, 0.55, true)
		upO := rnnTestTensor(t, []int{2, 2, 4}, 0.75, false)
		upH := rnnTestTensor(t, []int{4, 2, 2}, 0.85, false)
		upC := rnnTestTensor(t, []int{4, 2, 2}, 0.95, false)
		defer x.Close()
		defer h0.Close()
		defer c0.Close()
		defer upO.Close()
		defer upH.Close()
		defer upC.Close()
		out, hn, cn := m.Forward(x, h0, c0)
		loss := Add(Add(SumAll(Mul(out, upO)), SumAll(Mul(hn, upH))), SumAll(Mul(cn, upC)))
		inputs := append([]*Tensor{x, h0, c0}, rnnTestFusedParams(t, m.StateModule())...)
		rnnTestCheckRetainGraph(t, "LSTM", loss, inputs)
	})

	t.Run("LSTMCell", func(t *testing.T) {
		cell, err := NewLSTMCell(3, 2, true, tensor.CPU, rand.New(rand.NewSource(53)))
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
		nh, nc := cell.Forward(x, h, c)
		loss := Add(SumAll(Mul(nh, upH)), SumAll(Mul(nc, upC)))
		inputs := []*Tensor{x, h, c, cell.WeightIH, cell.WeightHH, cell.BiasIH, cell.BiasHH}
		rnnTestCheckRetainGraph(t, "LSTMCell", loss, inputs)
	})
}

func TestRNNFusedCPUNoGradAndDropout(t *testing.T) {
	t.Run("NoGrad", func(t *testing.T) {
		g, err := NewGRU(2, 2, RNNOptions{NumLayers: 2, Bidirectional: true}, tensor.CPU, rand.New(rand.NewSource(61)))
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		x := rnnTestTensor(t, []int{2, 3, 2}, 0.2, false)
		defer x.Close()
		NoGrad(func() {
			out, hn := g.Forward(x, nil)
			if out.RequiresGrad || out.backward != nil || hn.RequiresGrad || hn.backward != nil {
				t.Fatal("NoGrad GRU recorded history")
			}
			out.ReleaseGraph()
			hn.ReleaseGraph()
		})

		m, err := NewLSTM(2, 2, RNNOptions{NumLayers: 2, Bidirectional: true}, tensor.CPU, rand.New(rand.NewSource(62)))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		NoGrad(func() {
			out, hn, cn := m.Forward(x, nil, nil)
			if out.RequiresGrad || out.backward != nil || hn.RequiresGrad || hn.backward != nil || cn.RequiresGrad || cn.backward != nil {
				t.Fatal("NoGrad LSTM recorded history")
			}
			out.ReleaseGraph()
			hn.ReleaseGraph()
			cn.ReleaseGraph()
		})

		cell, err := NewLSTMCell(2, 2, true, tensor.CPU, rand.New(rand.NewSource(63)))
		if err != nil {
			t.Fatal(err)
		}
		defer cell.Close()
		x2 := rnnTestTensor(t, []int{2, 2}, 0.1, false)
		defer x2.Close()
		NoGrad(func() {
			nh, nc := cell.Forward(x2, nil, nil)
			if nh.RequiresGrad || nh.backward != nil || nc.RequiresGrad || nc.backward != nil {
				t.Fatal("NoGrad LSTMCell recorded history")
			}
			nh.ReleaseGraph()
			nc.ReleaseGraph()
		})
	})

	t.Run("LSTMDropoutDeterministic", func(t *testing.T) {
		m, err := NewLSTM(2, 2, RNNOptions{NumLayers: 2, Dropout: 0.5, DropoutSeed: 42}, tensor.CPU, rand.New(rand.NewSource(64)))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		m0, err := NewLSTM(2, 2, RNNOptions{NumLayers: 2}, tensor.CPU, rand.New(rand.NewSource(65)))
		if err != nil {
			t.Fatal(err)
		}
		defer m0.Close()
		if err := m0.StateModule().LoadStateDict(m.StateModule().StateDict()); err != nil {
			t.Fatal(err)
		}
		x := rnnTestTensor(t, []int{2, 3, 2}, 0.3, false)
		defer x.Close()
		m.Train(true)
		m0.Train(false)
		m.seed.Store(42)
		o1, h1, c1 := m.Forward(x, nil, nil)
		v1o, v1h, v1c := rnnTestValues(t, o1), rnnTestValues(t, h1), rnnTestValues(t, c1)
		o1.ReleaseGraph()
		h1.ReleaseGraph()
		c1.ReleaseGraph()
		m.seed.Store(42)
		o2, h2, c2 := m.Forward(x, nil, nil)
		rnnTestSame(t, "LSTM dropout output", v1o, rnnTestValues(t, o2))
		rnnTestSame(t, "LSTM dropout hn", v1h, rnnTestValues(t, h2))
		rnnTestSame(t, "LSTM dropout cn", v1c, rnnTestValues(t, c2))
		o2.ReleaseGraph()
		h2.ReleaseGraph()
		c2.ReleaseGraph()
		o0, h0, c0 := m0.Forward(x, nil, nil)
		noDrop := rnnTestValues(t, o0)
		var differs bool
		for i, v := range v1o {
			if v != noDrop[i] {
				differs = true
				break
			}
		}
		if !differs {
			t.Fatal("LSTM training dropout did not alter output")
		}
		o0.ReleaseGraph()
		h0.ReleaseGraph()
		c0.ReleaseGraph()
	})
}

func TestRNNFusedCPUAVXParity(t *testing.T) {
	const batch, seq, inputSize, hidden = 2, 3, 2, 10
	cases := []struct {
		name string
		opts RNNOptions
	}{
		{"one_layer", RNNOptions{NumLayers: 1}},
		{"two_layer_bidirectional", RNNOptions{NumLayers: 2, Bidirectional: true}},
	}
	for _, tc := range cases {
		t.Run("GRU/"+tc.name, func(t *testing.T) {
			g, err := NewGRU(inputSize, hidden, tc.opts, tensor.CPU, rand.New(rand.NewSource(71)))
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
			h0 := rnnTestTensor(t, []int{tc.opts.NumLayers * dirs, batch, hidden}, 0.55, false)
			defer h0.Close()
			out, hn := g.Forward(x, h0)
			defer out.ReleaseGraph()
			defer hn.ReleaseGraph()
			wantOut, wantHn := rnnRefGRUForward(t, g, rnnTestValues(t, x), batch, seq, rnnTestValues(t, h0))
			rnnTestClose(t, "GRU AVX output", rnnTestValues(t, out), wantOut, 2e-4)
			rnnTestClose(t, "GRU AVX hn", rnnTestValues(t, hn), wantHn, 2e-4)
		})
		t.Run("LSTM/"+tc.name, func(t *testing.T) {
			m, err := NewLSTM(inputSize, hidden, tc.opts, tensor.CPU, rand.New(rand.NewSource(72)))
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
			h0 := rnnTestTensor(t, []int{tc.opts.NumLayers * dirs, batch, hidden}, 0.45, false)
			c0 := rnnTestTensor(t, []int{tc.opts.NumLayers * dirs, batch, hidden}, 0.65, false)
			defer h0.Close()
			defer c0.Close()
			out, hn, cn := m.Forward(x, h0, c0)
			defer out.ReleaseGraph()
			defer hn.ReleaseGraph()
			defer cn.ReleaseGraph()
			wantOut, wantHn, wantCn := rnnRefLSTMForward(t, m, rnnTestValues(t, x), batch, seq, rnnTestValues(t, h0), rnnTestValues(t, c0))
			rnnTestClose(t, "LSTM AVX output", rnnTestValues(t, out), wantOut, 2e-4)
			rnnTestClose(t, "LSTM AVX hn", rnnTestValues(t, hn), wantHn, 2e-4)
			rnnTestClose(t, "LSTM AVX cn", rnnTestValues(t, cn), wantCn, 2e-4)
		})
	}
}

func TestRNNFusedCPUAVXGradCheck(t *testing.T) {
	const hidden = 10
	t.Run("GRULayer", func(t *testing.T) {
		g, err := NewGRU(2, hidden, RNNOptions{}, tensor.CPU, rand.New(rand.NewSource(73)))
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		x := rnnTestTensor(t, []int{1, 2, 2}, 0.15, true)
		h0 := rnnTestTensor(t, []int{1, 1, hidden}, 0.45, true)
		upO := rnnTestTensor(t, []int{1, 2, hidden}, 0.65, false)
		upH := rnnTestTensor(t, []int{1, 1, hidden}, 0.85, false)
		defer x.Close()
		defer h0.Close()
		defer upO.Close()
		defer upH.Close()
		inputs := append([]*Tensor{x, h0}, rnnTestFusedParams(t, g.StateModule())...)
		if err := GradCheck(func(in ...*Tensor) *Tensor {
			out, hn := g.Forward(in[0], in[1])
			return Add(SumAll(Mul(out, upO)), SumAll(Mul(hn, upH)))
		}, inputs, 1e-3, 2e-2, 2e-2); err != nil {
			t.Fatalf("GRU AVX GradCheck: %v", err)
		}
	})
	t.Run("LSTMLayer", func(t *testing.T) {
		m, err := NewLSTM(2, hidden, RNNOptions{}, tensor.CPU, rand.New(rand.NewSource(74)))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		x := rnnTestTensor(t, []int{1, 2, 2}, 0.15, true)
		h0 := rnnTestTensor(t, []int{1, 1, hidden}, 0.45, true)
		c0 := rnnTestTensor(t, []int{1, 1, hidden}, 0.55, true)
		upO := rnnTestTensor(t, []int{1, 2, hidden}, 0.65, false)
		upH := rnnTestTensor(t, []int{1, 1, hidden}, 0.85, false)
		upC := rnnTestTensor(t, []int{1, 1, hidden}, 0.95, false)
		defer x.Close()
		defer h0.Close()
		defer c0.Close()
		defer upO.Close()
		defer upH.Close()
		defer upC.Close()
		inputs := append([]*Tensor{x, h0, c0}, rnnTestFusedParams(t, m.StateModule())...)
		if err := GradCheck(func(in ...*Tensor) *Tensor {
			out, hn, cn := m.Forward(in[0], in[1], in[2])
			return Add(Add(SumAll(Mul(out, upO)), SumAll(Mul(hn, upH))), SumAll(Mul(cn, upC)))
		}, inputs, 1e-3, 2e-2, 2e-2); err != nil {
			t.Fatalf("LSTM AVX GradCheck: %v", err)
		}
	})
}

func rnnBenchTensor(b *testing.B, shape []int, seed float64, grad bool) *Tensor {
	b.Helper()
	n := 1
	for _, d := range shape {
		n *= d
	}
	data := make([]float32, n)
	for i := range data {
		data[i] = float32(math.Sin(float64(i+1)*0.731+seed) * 0.5)
	}
	v, err := New(data, shape, tensor.CPU, grad)
	if err != nil {
		b.Fatal(err)
	}
	return v
}

func benchmarkRNNForwardCPU(b *testing.B, kind string) {
	const batch, seq, inputSize, hidden = 8, 64, 128, 128
	var mod *Module
	var g *GRU
	var m *LSTM
	if kind == "gru" {
		var err error
		g, err = NewGRU(inputSize, hidden, RNNOptions{NumLayers: 1}, tensor.CPU, rand.New(rand.NewSource(1)))
		if err != nil {
			b.Fatal(err)
		}
		defer g.Close()
		mod = g.StateModule()
	} else {
		var err error
		m, err = NewLSTM(inputSize, hidden, RNNOptions{NumLayers: 1}, tensor.CPU, rand.New(rand.NewSource(2)))
		if err != nil {
			b.Fatal(err)
		}
		defer m.Close()
		mod = m.StateModule()
	}
	_ = mod
	x := rnnBenchTensor(b, []int{batch, seq, inputSize}, 0.2, false)
	defer x.Close()
	b.ReportAllocs()
	b.ResetTimer()
	NoGrad(func() {
		for i := 0; i < b.N; i++ {
			if kind == "gru" {
				out, hn := g.Forward(x, nil)
				out.ReleaseGraph()
				hn.ReleaseGraph()
			} else {
				out, hn, cn := m.Forward(x, nil, nil)
				out.ReleaseGraph()
				hn.ReleaseGraph()
				cn.ReleaseGraph()
			}
		}
	})
}

func BenchmarkGRUForwardCPU(b *testing.B)  { benchmarkRNNForwardCPU(b, "gru") }
func BenchmarkLSTMForwardCPU(b *testing.B) { benchmarkRNNForwardCPU(b, "lstm") }

func benchmarkRNNTrainStepCPU(b *testing.B, kind string) {
	const batch, seq, inputSize, hidden = 8, 64, 128, 128
	if kind == "gru" {
		g, err := NewGRU(inputSize, hidden, RNNOptions{NumLayers: 1}, tensor.CPU, rand.New(rand.NewSource(3)))
		if err != nil {
			b.Fatal(err)
		}
		defer g.Close()
		params := rnnTestFusedParamsB(b, g.StateModule())
		x := rnnBenchTensor(b, []int{batch, seq, inputSize}, 0.2, false)
		defer x.Close()
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			for _, p := range params {
				p.ZeroGrad()
			}
			out, hn := g.Forward(x, nil)
			loss := Add(SumAll(out), SumAll(hn))
			if err := loss.Backward(); err != nil {
				b.Fatal(err)
			}
			loss.ReleaseGraph()
		}
	} else {
		m, err := NewLSTM(inputSize, hidden, RNNOptions{NumLayers: 1}, tensor.CPU, rand.New(rand.NewSource(4)))
		if err != nil {
			b.Fatal(err)
		}
		defer m.Close()
		params := rnnTestFusedParamsB(b, m.StateModule())
		x := rnnBenchTensor(b, []int{batch, seq, inputSize}, 0.2, false)
		defer x.Close()
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			for _, p := range params {
				p.ZeroGrad()
			}
			out, hn, cn := m.Forward(x, nil, nil)
			loss := Add(Add(SumAll(out), SumAll(hn)), SumAll(cn))
			if err := loss.Backward(); err != nil {
				b.Fatal(err)
			}
			loss.ReleaseGraph()
		}
	}
}

func rnnTestFusedParamsB(b *testing.B, mod *Module) []*Tensor {
	b.Helper()
	var out []*Tensor
	for _, p := range mod.NamedParameters() {
		out = append(out, p.Value)
	}
	return out
}

func BenchmarkGRUTrainStepCPU(b *testing.B)  { benchmarkRNNTrainStepCPU(b, "gru") }
func BenchmarkLSTMTrainStepCPU(b *testing.B) { benchmarkRNNTrainStepCPU(b, "lstm") }
