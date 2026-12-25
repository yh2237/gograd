package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"sync/atomic"

	"github.com/yh2237/gograd/tensor"
)

type rnnCellParams struct {
	weightIH, weightHH, biasIH, biasHH *Tensor
	parameters                         []Parameter
}

func (p *rnnCellParams) close() {
	for _, t := range []*Tensor{p.weightIH, p.weightHH, p.biasIH, p.biasHH} {
		if t != nil {
			t.Close()
		}
	}
}

func newRNNCellParams(gates, inputSize, hiddenSize int, bias bool, device tensor.Device, rng *rand.Rand) (*rnnCellParams, error) {
	if rng == nil {
		rng = rand.New(rand.NewSource(1))
	}
	bound := 1 / math.Sqrt(float64(hiddenSize))
	init := func(int) float32 { return float32((rng.Float64()*2 - 1) * bound) }
	p := &rnnCellParams{}
	var err error
	if p.weightIH, err = layerParameter([]int{gates * hiddenSize, inputSize}, device, init); err != nil {
		p.close()
		return nil, err
	}
	p.parameters = append(p.parameters, Parameter{"weight_ih", p.weightIH})
	if p.weightHH, err = layerParameter([]int{gates * hiddenSize, hiddenSize}, device, init); err != nil {
		p.close()
		return nil, err
	}
	p.parameters = append(p.parameters, Parameter{"weight_hh", p.weightHH})
	if bias {
		if p.biasIH, err = layerParameter([]int{gates * hiddenSize}, device, init); err != nil {
			p.close()
			return nil, err
		}
		p.parameters = append(p.parameters, Parameter{"bias_ih", p.biasIH})
		if p.biasHH, err = layerParameter([]int{gates * hiddenSize}, device, init); err != nil {
			p.close()
			return nil, err
		}
		p.parameters = append(p.parameters, Parameter{"bias_hh", p.biasHH})
	}
	return p, nil
}

func closeModuleState(m *Module) {
	if m == nil {
		return
	}
	for _, entries := range [][]Parameter{m.Parameters, m.Buffers} {
		for _, p := range entries {
			if p.Value != nil {
				p.Value.Close()
			}
		}
	}
	for _, child := range m.Children {
		closeModuleState(child.Module)
	}
}

func rnnZeros(like *Tensor, shape []int) *Tensor {
	z, err := Zeros(shape, like.Device, false)
	if err != nil {
		panic(err)
	}
	z.ephemeral = true
	z.execution = like.execution
	return z
}

func rnnSliceState(state *Tensor, idx int) *Tensor {
	return SqueezeAxis(Slice(state, 0, idx, idx+1), 0)
}

func validateRNNState(state *Tensor, name string, rows, batch, hidden int) {
	if state == nil {
		return
	}
	if len(state.Shape) != 3 || state.Shape[0] != rows || state.Shape[1] != batch || state.Shape[2] != hidden {
		panic("autograd: invalid " + name + " shape")
	}
}

type GRUCell struct {
	Module
	InputSize, HiddenSize              int
	WeightIH, WeightHH, BiasIH, BiasHH *Tensor
}

func NewGRUCell(inputSize, hiddenSize int, bias bool, device tensor.Device, rng *rand.Rand) (*GRUCell, error) {
	if inputSize < 1 || hiddenSize < 1 || hiddenSize > math.MaxInt/4 {
		return nil, fmt.Errorf("autograd: invalid GRUCell dimensions")
	}
	p, err := newRNNCellParams(3, inputSize, hiddenSize, bias, device, rng)
	if err != nil {
		return nil, err
	}
	c := &GRUCell{
		InputSize: inputSize, HiddenSize: hiddenSize,
		WeightIH: p.weightIH, WeightHH: p.weightHH, BiasIH: p.biasIH, BiasHH: p.biasHH,
	}
	c.Module.Parameters = p.parameters
	return c, nil
}

func (c *GRUCell) StateModule() *Module { return &c.Module }
func (c *GRUCell) Train(training bool)  { c.Module.Train(training) }
func (c *GRUCell) Close()               { closeModuleState(&c.Module) }

func (c *GRUCell) Forward(x, h *Tensor) *Tensor {
	if x == nil || len(x.Shape) != 2 || x.Shape[1] != c.InputSize {
		panic("autograd: invalid GRUCell input shape")
	}
	batch := x.Shape[0]
	if h == nil {
		h = rnnZeros(x, []int{batch, c.HiddenSize})
	} else if len(h.Shape) != 2 || h.Shape[0] != batch || h.Shape[1] != c.HiddenSize {
		panic("autograd: invalid GRUCell hidden shape")
	}
	gi := matMulTransBBias(x, c.WeightIH, c.BiasIH)
	gh := matMulTransBBias(h, c.WeightHH, c.BiasHH)
	hidden := c.HiddenSize
	ir, iz, in := Slice(gi, 1, 0, hidden), Slice(gi, 1, hidden, 2*hidden), Slice(gi, 1, 2*hidden, 3*hidden)
	hr, hz, hn := Slice(gh, 1, 0, hidden), Slice(gh, 1, hidden, 2*hidden), Slice(gh, 1, 2*hidden, 3*hidden)
	r := Sigmoid(Add(ir, hr))
	z := Sigmoid(Add(iz, hz))
	n := Tanh(Add(in, Mul(r, hn)))
	return Add(Mul(AddScalar(MulScalar(z, -1), 1), n), Mul(z, h))
}

type LSTMCell struct {
	Module
	InputSize, HiddenSize              int
	WeightIH, WeightHH, BiasIH, BiasHH *Tensor
}

func NewLSTMCell(inputSize, hiddenSize int, bias bool, device tensor.Device, rng *rand.Rand) (*LSTMCell, error) {
	if inputSize < 1 || hiddenSize < 1 || hiddenSize > math.MaxInt/4 {
		return nil, fmt.Errorf("autograd: invalid LSTMCell dimensions")
	}
	p, err := newRNNCellParams(4, inputSize, hiddenSize, bias, device, rng)
	if err != nil {
		return nil, err
	}
	c := &LSTMCell{
		InputSize: inputSize, HiddenSize: hiddenSize,
		WeightIH: p.weightIH, WeightHH: p.weightHH, BiasIH: p.biasIH, BiasHH: p.biasHH,
	}
	c.Module.Parameters = p.parameters
	return c, nil
}

func (c *LSTMCell) StateModule() *Module { return &c.Module }
func (c *LSTMCell) Train(training bool)  { c.Module.Train(training) }
func (c *LSTMCell) Close()               { closeModuleState(&c.Module) }

func (c *LSTMCell) Forward(x, h, cellState *Tensor) (nextH, nextC *Tensor) {
	if x == nil || len(x.Shape) != 2 || x.Shape[1] != c.InputSize {
		panic("autograd: invalid LSTMCell input shape")
	}
	batch := x.Shape[0]
	if h == nil {
		h = rnnZeros(x, []int{batch, c.HiddenSize})
	} else if len(h.Shape) != 2 || h.Shape[0] != batch || h.Shape[1] != c.HiddenSize {
		panic("autograd: invalid LSTMCell hidden shape")
	}
	if cellState == nil {
		cellState = rnnZeros(x, []int{batch, c.HiddenSize})
	} else if len(cellState.Shape) != 2 || cellState.Shape[0] != batch || cellState.Shape[1] != c.HiddenSize {
		panic("autograd: invalid LSTMCell cell shape")
	}
	gates := Add(matMulTransBBias(x, c.WeightIH, c.BiasIH), matMulTransBBias(h, c.WeightHH, c.BiasHH))
	hidden := c.HiddenSize
	i := Sigmoid(Slice(gates, 1, 0, hidden))
	f := Sigmoid(Slice(gates, 1, hidden, 2*hidden))
	g := Tanh(Slice(gates, 1, 2*hidden, 3*hidden))
	o := Sigmoid(Slice(gates, 1, 3*hidden, 4*hidden))
	nextC = Add(Mul(f, cellState), Mul(i, g))
	nextH = Mul(o, Tanh(nextC))
	return nextH, nextC
}

type RNNOptions struct {
	NumLayers     int
	NoBias        bool
	Bidirectional bool
	Dropout       float32
	DropoutSeed   uint64
}

func normalizeRNNOptions(opts RNNOptions) (RNNOptions, error) {
	if opts.NumLayers == 0 {
		opts.NumLayers = 1
	}
	if opts.NumLayers < 0 {
		return opts, fmt.Errorf("autograd: invalid RNN layer count")
	}
	if opts.Dropout < 0 || opts.Dropout >= 1 || math.IsNaN(float64(opts.Dropout)) {
		return opts, fmt.Errorf("autograd: invalid RNN dropout")
	}
	return opts, nil
}

func rnnChildName(layer, direction int) string {
	if direction == 1 {
		return fmt.Sprintf("layer_%d_reverse", layer)
	}
	return fmt.Sprintf("layer_%d", layer)
}

type GRU struct {
	Module
	InputSize, HiddenSize, NumLayers int
	Bidirectional                    bool
	Dropout                          float32
	Training                         bool
	seed                             atomic.Uint64
	cells                            [][]*GRUCell
}

func NewGRU(inputSize, hiddenSize int, opts RNNOptions, device tensor.Device, rng *rand.Rand) (*GRU, error) {
	if inputSize < 1 || hiddenSize < 1 || hiddenSize > math.MaxInt/4 {
		return nil, fmt.Errorf("autograd: invalid GRU dimensions")
	}
	o, err := normalizeRNNOptions(opts)
	if err != nil {
		return nil, err
	}
	if rng == nil {
		rng = rand.New(rand.NewSource(1))
	}
	dirs := 1
	if o.Bidirectional {
		dirs = 2
	}
	g := &GRU{
		InputSize: inputSize, HiddenSize: hiddenSize, NumLayers: o.NumLayers,
		Bidirectional: o.Bidirectional, Dropout: o.Dropout, Training: true,
	}
	g.seed.Store(o.DropoutSeed)
	g.cells = make([][]*GRUCell, o.NumLayers)
	for l := 0; l < o.NumLayers; l++ {
		layerInput := inputSize
		if l > 0 {
			layerInput = hiddenSize * dirs
		}
		g.cells[l] = make([]*GRUCell, 0, dirs)
		for d := 0; d < dirs; d++ {
			cell, err := NewGRUCell(layerInput, hiddenSize, !o.NoBias, device, rng)
			if err != nil {
				g.Close()
				return nil, err
			}
			g.cells[l] = append(g.cells[l], cell)
			g.Module.Children = append(g.Module.Children, NamedModule{Name: rnnChildName(l, d), Module: cell.StateModule()})
		}
	}
	g.Module.OnTrainingChange = func(training bool) { g.Training = training }
	g.Module.Train(true)
	return g, nil
}

func (g *GRU) StateModule() *Module { return &g.Module }
func (g *GRU) Train(training bool)  { g.Module.Train(training) }
func (g *GRU) Close()               { closeModuleState(&g.Module) }

func (g *GRU) nextDropoutSeed() uint32 {
	return uint32(g.seed.Add(1) - 1)
}

func (g *GRU) Forward(x, h0 *Tensor) (output, hn *Tensor) {
	if x == nil || len(x.Shape) != 3 || x.Shape[2] != g.InputSize || x.Shape[0] < 1 || x.Shape[1] < 1 {
		panic("autograd: invalid GRU input shape")
	}
	batch, seq := x.Shape[0], x.Shape[1]
	dirs := 1
	if g.Bidirectional {
		dirs = 2
	}
	validateRNNState(h0, "GRU h0", g.NumLayers*dirs, batch, g.HiddenSize)
	input := x
	hnParts := make([]*Tensor, 0, g.NumLayers*dirs)
	for l := 0; l < g.NumLayers; l++ {
		dirOuts := make([]*Tensor, 0, dirs)
		finalH := make([]*Tensor, 0, dirs)
		for d := 0; d < dirs; d++ {
			idx := l*dirs + d
			var h *Tensor
			if h0 == nil {
				h = rnnZeros(input, []int{batch, g.HiddenSize})
			} else {
				h = rnnSliceState(h0, idx)
			}
			outs := make([]*Tensor, seq)
			cell := g.cells[l][d]
			if d == 0 {
				for t := 0; t < seq; t++ {
					xt := SqueezeAxis(Slice(input, 1, t, t+1), 1)
					h = cell.Forward(xt, h)
					outs[t] = h
				}
			} else {
				for t := seq - 1; t >= 0; t-- {
					xt := SqueezeAxis(Slice(input, 1, t, t+1), 1)
					h = cell.Forward(xt, h)
					outs[t] = h
				}
			}
			dirOuts = append(dirOuts, Stack(1, outs...))
			finalH = append(finalH, h)
		}
		hnParts = append(hnParts, Stack(0, finalH...))
		var layerOut *Tensor
		if dirs == 1 {
			layerOut = dirOuts[0]
		} else {
			layerOut = Concat(2, dirOuts[0], dirOuts[1])
		}
		if l < g.NumLayers-1 && g.Dropout > 0 && g.Training {
			layerOut = Dropout(layerOut, g.Dropout, g.nextDropoutSeed(), true)
		}
		input = layerOut
	}
	return input, Concat(0, hnParts...)
}

type LSTM struct {
	Module
	InputSize, HiddenSize, NumLayers int
	Bidirectional                    bool
	Dropout                          float32
	Training                         bool
	seed                             atomic.Uint64
	cells                            [][]*LSTMCell
}

func NewLSTM(inputSize, hiddenSize int, opts RNNOptions, device tensor.Device, rng *rand.Rand) (*LSTM, error) {
	if inputSize < 1 || hiddenSize < 1 || hiddenSize > math.MaxInt/4 {
		return nil, fmt.Errorf("autograd: invalid LSTM dimensions")
	}
	o, err := normalizeRNNOptions(opts)
	if err != nil {
		return nil, err
	}
	if rng == nil {
		rng = rand.New(rand.NewSource(1))
	}
	dirs := 1
	if o.Bidirectional {
		dirs = 2
	}
	m := &LSTM{
		InputSize: inputSize, HiddenSize: hiddenSize, NumLayers: o.NumLayers,
		Bidirectional: o.Bidirectional, Dropout: o.Dropout, Training: true,
	}
	m.seed.Store(o.DropoutSeed)
	m.cells = make([][]*LSTMCell, o.NumLayers)
	for l := 0; l < o.NumLayers; l++ {
		layerInput := inputSize
		if l > 0 {
			layerInput = hiddenSize * dirs
		}
		m.cells[l] = make([]*LSTMCell, 0, dirs)
		for d := 0; d < dirs; d++ {
			cell, err := NewLSTMCell(layerInput, hiddenSize, !o.NoBias, device, rng)
			if err != nil {
				m.Close()
				return nil, err
			}
			m.cells[l] = append(m.cells[l], cell)
			m.Module.Children = append(m.Module.Children, NamedModule{Name: rnnChildName(l, d), Module: cell.StateModule()})
		}
	}
	m.Module.OnTrainingChange = func(training bool) { m.Training = training }
	m.Module.Train(true)
	return m, nil
}

func (m *LSTM) StateModule() *Module { return &m.Module }
func (m *LSTM) Train(training bool)  { m.Module.Train(training) }
func (m *LSTM) Close()               { closeModuleState(&m.Module) }

func (m *LSTM) nextDropoutSeed() uint32 {
	return uint32(m.seed.Add(1) - 1)
}

func (m *LSTM) Forward(x, h0, c0 *Tensor) (output, hn, cn *Tensor) {
	if x == nil || len(x.Shape) != 3 || x.Shape[2] != m.InputSize || x.Shape[0] < 1 || x.Shape[1] < 1 {
		panic("autograd: invalid LSTM input shape")
	}
	batch, seq := x.Shape[0], x.Shape[1]
	dirs := 1
	if m.Bidirectional {
		dirs = 2
	}
	validateRNNState(h0, "LSTM h0", m.NumLayers*dirs, batch, m.HiddenSize)
	validateRNNState(c0, "LSTM c0", m.NumLayers*dirs, batch, m.HiddenSize)
	input := x
	hnParts := make([]*Tensor, 0, m.NumLayers*dirs)
	cnParts := make([]*Tensor, 0, m.NumLayers*dirs)
	for l := 0; l < m.NumLayers; l++ {
		dirOuts := make([]*Tensor, 0, dirs)
		finalH := make([]*Tensor, 0, dirs)
		finalC := make([]*Tensor, 0, dirs)
		for d := 0; d < dirs; d++ {
			idx := l*dirs + d
			var h, cellState *Tensor
			if h0 == nil {
				h = rnnZeros(input, []int{batch, m.HiddenSize})
			} else {
				h = rnnSliceState(h0, idx)
			}
			if c0 == nil {
				cellState = rnnZeros(input, []int{batch, m.HiddenSize})
			} else {
				cellState = rnnSliceState(c0, idx)
			}
			outs := make([]*Tensor, seq)
			cell := m.cells[l][d]
			if d == 0 {
				for t := 0; t < seq; t++ {
					xt := SqueezeAxis(Slice(input, 1, t, t+1), 1)
					h, cellState = cell.Forward(xt, h, cellState)
					outs[t] = h
				}
			} else {
				for t := seq - 1; t >= 0; t-- {
					xt := SqueezeAxis(Slice(input, 1, t, t+1), 1)
					h, cellState = cell.Forward(xt, h, cellState)
					outs[t] = h
				}
			}
			dirOuts = append(dirOuts, Stack(1, outs...))
			finalH = append(finalH, h)
			finalC = append(finalC, cellState)
		}
		hnParts = append(hnParts, Stack(0, finalH...))
		cnParts = append(cnParts, Stack(0, finalC...))
		var layerOut *Tensor
		if dirs == 1 {
			layerOut = dirOuts[0]
		} else {
			layerOut = Concat(2, dirOuts[0], dirOuts[1])
		}
		if l < m.NumLayers-1 && m.Dropout > 0 && m.Training {
			layerOut = Dropout(layerOut, m.Dropout, m.nextDropoutSeed(), true)
		}
		input = layerOut
	}
	return input, Concat(0, hnParts...), Concat(0, cnParts...)
}
