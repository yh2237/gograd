package autograd

import (
	encodingbinary "encoding/binary"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

var DilatedTCNDilations = []int{1, 2, 4, 8, 1, 2, 4, 8}

type DilatedTCN struct {
	Module        Module
	Token         *EmbeddingLayer
	Input, Output *Conv1dLayer
	Blocks        []*Conv1dLayer
	Norms         []*LayerNormLayer
	Dropout       DropoutLayer
	GELU          GELULayer
	Continuous    int
}

func NewDilatedTCN(continuous int, device tensor.Device, seed int64) (*DilatedTCN, error) {
	return NewDilatedTCNWithTokens(40, continuous, device, seed)
}

func NewDilatedTCNWithTokens(tokens, continuous int, device tensor.Device, seed int64) (*DilatedTCN, error) {
	if continuous < 1 {
		return nil, fmt.Errorf("autograd: invalid continuous width")
	}
	if tokens < 1 {
		return nil, fmt.Errorf("autograd: invalid token count")
	}
	rng := rand.New(rand.NewSource(seed))
	m := &DilatedTCN{Continuous: continuous, Dropout: DropoutLayer{Probability: .15, Training: true}}
	var e error
	if m.Token, e = NewEmbeddingLayer(tokens, 32, -1, device, rng); e != nil {
		return nil, e
	}
	if m.Input, e = NewConv1dLayer(96+continuous, 128, 1, 1, device, rng); e != nil {
		return nil, e
	}
	m.Module.Children = append(m.Module.Children, NamedModule{"token", m.Token.StateModule()}, NamedModule{"inp", m.Input.StateModule()})
	for i, d := range DilatedTCNDilations {
		block, e := NewConv1dLayer(128, 128, 5, d, device, rng)
		if e != nil {
			return nil, e
		}
		norm, e := NewLayerNormLayer(128, 1e-5, device)
		if e != nil {
			return nil, e
		}
		m.Blocks = append(m.Blocks, block)
		m.Norms = append(m.Norms, norm)
		m.Module.Children = append(m.Module.Children, NamedModule{fmt.Sprintf("blocks.%d", i), block.StateModule()}, NamedModule{fmt.Sprintf("norms.%d", i), norm.StateModule()})
	}
	if m.Output, e = NewConv1dLayer(128, 80, 1, 1, device, rng); e != nil {
		return nil, e
	}
	m.Module.Children = append(m.Module.Children, NamedModule{"out", m.Output.StateModule()})
	m.Module.OnTrainingChange = m.Dropout.Train
	m.Module.Train(true)
	return m, nil
}
func (m *DilatedTCN) Parameters() []Parameter { return m.Module.NamedParameters() }
func (m *DilatedTCN) Train(training bool)     { m.Module.Train(training) }
func (m *DilatedTCN) Forward(ids []int, cont *Tensor, seed uint32) *Tensor {
	s := cont.Shape
	if len(s) != 3 || s[2] != m.Continuous || len(ids) != s[0]*s[1]*3 {
		panic("autograd: tcn input shape")
	}
	token := Reshape(m.Token.Forward(ids, []int{s[0], s[1], 3}), s[0], s[1], 96)
	h := m.Input.Forward(Concat(2, token, cont))
	for i := range m.Blocks {
		y := m.Blocks[i].Forward(h)
		y = m.Norms[i].Forward(y)
		y = m.GELU.Forward(y)
		y = m.Dropout.Forward(y, seed+uint32(i))
		h = Add(h, y)
	}
	return m.Output.Forward(h)
}

type MultiHeadTCN struct {
	Module        Module
	Token         *EmbeddingLayer
	Input, Output *Conv1dLayer
	Blocks        []*Conv1dLayer
	Norms         []*LayerNormLayer
	Dropout       DropoutLayer
	GELU          GELULayer
	Continuous    int

	AuxInput     *Conv1dLayer
	AuxBlocks    []*Conv1dLayer
	AuxNorms     []*LayerNormLayer
	AuxOutput    *Conv1dLayer
	AuxContext   int
	MetricOutput *Conv1dLayer
}

func NewMultiHeadTCN(tokens, continuous, auxContext int, device tensor.Device, seed int64) (*MultiHeadTCN, error) {
	return NewMultiHeadTCNWithAuxDilations(tokens, continuous, auxContext, DilatedTCNDilations, device, seed)
}

func NewMultiHeadTCNWithAuxDilations(tokens, continuous, auxContext int, auxDilations []int, device tensor.Device, seed int64) (*MultiHeadTCN, error) {
	if len(auxDilations) == 0 {
		return nil, fmt.Errorf("autograd: empty aux dilation schedule")
	}
	for _, d := range auxDilations {
		if d < 1 {
			return nil, fmt.Errorf("autograd: invalid aux dilation %d", d)
		}
	}
	if continuous < 1 {
		return nil, fmt.Errorf("autograd: invalid continuous width")
	}
	if tokens < 1 {
		return nil, fmt.Errorf("autograd: invalid token count")
	}
	if auxContext < 1 {
		return nil, fmt.Errorf("autograd: invalid aux context width")
	}
	rng := rand.New(rand.NewSource(seed))
	m := &MultiHeadTCN{Continuous: continuous, AuxContext: auxContext, Dropout: DropoutLayer{Probability: .15, Training: true}}
	var e error
	if m.Token, e = NewEmbeddingLayer(tokens, 32, -1, device, rng); e != nil {
		return nil, e
	}
	if m.Input, e = NewConv1dLayer(96+continuous, 128, 1, 1, device, rng); e != nil {
		return nil, e
	}
	m.Module.Children = append(m.Module.Children, NamedModule{"token", m.Token.StateModule()}, NamedModule{"inp", m.Input.StateModule()})
	for i, d := range DilatedTCNDilations {
		block, e := NewConv1dLayer(128, 128, 5, d, device, rng)
		if e != nil {
			return nil, e
		}
		norm, e := NewLayerNormLayer(128, 1e-5, device)
		if e != nil {
			return nil, e
		}
		m.Blocks = append(m.Blocks, block)
		m.Norms = append(m.Norms, norm)
		m.Module.Children = append(m.Module.Children, NamedModule{fmt.Sprintf("blocks.%d", i), block.StateModule()}, NamedModule{fmt.Sprintf("norms.%d", i), norm.StateModule()})
	}
	if m.Output, e = NewConv1dLayer(128, 80, 1, 1, device, rng); e != nil {
		return nil, e
	}
	m.Module.Children = append(m.Module.Children, NamedModule{"out", m.Output.StateModule()})
	if m.AuxInput, e = NewConv1dLayer(96+auxContext, 128, 1, 1, device, rng); e != nil {
		return nil, e
	}
	m.Module.Children = append(m.Module.Children, NamedModule{"aux_inp", m.AuxInput.StateModule()})
	for i, d := range auxDilations {
		block, e := NewConv1dLayer(128, 128, 5, d, device, rng)
		if e != nil {
			return nil, e
		}
		norm, e := NewLayerNormLayer(128, 1e-5, device)
		if e != nil {
			return nil, e
		}
		m.AuxBlocks = append(m.AuxBlocks, block)
		m.AuxNorms = append(m.AuxNorms, norm)
		m.Module.Children = append(m.Module.Children, NamedModule{fmt.Sprintf("aux_blocks.%d", i), block.StateModule()}, NamedModule{fmt.Sprintf("aux_norms.%d", i), norm.StateModule()})
	}
	if m.AuxOutput, e = NewConv1dLayer(128, 1, 1, 1, device, rng); e != nil {
		return nil, e
	}
	m.Module.Children = append(m.Module.Children, NamedModule{"aux_out", m.AuxOutput.StateModule()})
	if m.MetricOutput, e = NewConv1dLayer(128, 1, 1, 1, device, rng); e != nil {
		return nil, e
	}
	m.Module.Children = append(m.Module.Children, NamedModule{"metric_out", m.MetricOutput.StateModule()})
	m.Module.OnTrainingChange = m.Dropout.Train
	m.Module.Train(true)
	return m, nil
}

func (m *MultiHeadTCN) Parameters() []Parameter { return m.Module.NamedParameters() }
func (m *MultiHeadTCN) Train(training bool)     { m.Module.Train(training) }

func (m *MultiHeadTCN) Forward(ids []int, cont, auxCont *Tensor, seed uint32) (*Tensor, *Tensor, *Tensor) {
	s := cont.Shape
	if len(s) != 3 || s[2] != m.Continuous || len(ids) != s[0]*s[1]*3 {
		panic("autograd: tcn input shape")
	}
	token := Reshape(m.Token.Forward(ids, []int{s[0], s[1], 3}), s[0], s[1], 96)
	h := m.Input.Forward(Concat(2, token, cont))
	for i := range m.Blocks {
		y := m.Blocks[i].Forward(h)
		y = m.Norms[i].Forward(y)
		y = m.GELU.Forward(y)
		y = m.Dropout.Forward(y, seed+uint32(i))
		h = Add(h, y)
	}
	primary := m.Output.Forward(h)

	f := auxCont.Shape
	if len(f) != 3 || f[2] != m.AuxContext || f[0] != s[0] || f[1] != s[1] {
		panic("autograd: multi-head tcn aux input shape")
	}
	g := m.AuxInput.Forward(Concat(2, token, auxCont))
	for i := range m.AuxBlocks {
		y := m.AuxBlocks[i].Forward(g)
		y = m.AuxNorms[i].Forward(y)
		y = m.GELU.Forward(y)
		y = m.Dropout.Forward(y, seed+uint32(64+i))
		g = Add(g, y)
	}
	return primary, m.AuxOutput.Forward(g), m.MetricOutput.Forward(g)
}

func TestSaveSafeTensorsMetadata(t *testing.T) {
	m, e := NewDilatedTCN(4, tensor.CPU, 0)
	if e != nil {
		t.Fatal(e)
	}
	path := filepath.Join(t.TempDir(), "model.safetensors")
	meta := map[string]string{"format": "tcn-1", "tokens": "<pad> <unk>"}
	if e = m.Module.SaveSafeTensorsMetadata(path, meta); e != nil {
		t.Fatal(e)
	}
	data, e := os.ReadFile(path)
	if e != nil {
		t.Fatal(e)
	}
	hlen := encodingbinary.LittleEndian.Uint64(data[:8])
	var header map[string]json.RawMessage
	if e = json.Unmarshal(data[8:8+hlen], &header); e != nil {
		t.Fatal(e)
	}
	if len(header) != 38 {
		t.Fatalf("checkpoint entries %d, want 37 tensors plus metadata", len(header))
	}
	var got map[string]string
	if e = json.Unmarshal(header["__metadata__"], &got); e != nil {
		t.Fatal(e)
	}
	if got["format"] != meta["format"] {
		t.Fatalf("format %q", got["format"])
	}
	n, e := NewDilatedTCN(4, tensor.CPU, 1)
	if e != nil {
		t.Fatal(e)
	}
	if e = n.Module.LoadSafeTensors(path); e != nil {
		t.Fatal(e)
	}
	loaded := n.Module.StateDict()
	for name, values := range m.Module.StateDict() {
		closeValues(t, name, loaded[name], values, 0)
	}
}
