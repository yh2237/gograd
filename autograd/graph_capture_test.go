package autograd

import (
	"math"
	"math/rand"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

type captureSeqModel struct {
	params []Parameter
	emb    *Tensor
	inW    *Tensor
	inB    *Tensor
	convW  *Tensor
	convB  *Tensor
	gnW    *Tensor
	gnB    *Tensor
	outW   *Tensor
	outB   *Tensor
	idsBuf *IndexBuffer
}

func newCaptureSeqModel(device tensor.Device) (*captureSeqModel, error) {
	m := &captureSeqModel{}
	add := func(name string, shape ...int) (*Tensor, error) {
		v, err := Zeros(shape, device, true)
		if err != nil {
			return nil, err
		}
		m.params = append(m.params, Parameter{Name: name, Value: v})
		return v, nil
	}
	var err error
	if m.emb, err = add("emb", 16, 8); err != nil {
		return nil, err
	}
	if m.inW, err = add("in.w", 8, 12, 1); err != nil {
		return nil, err
	}
	if m.inB, err = add("in.b", 8); err != nil {
		return nil, err
	}
	if m.convW, err = add("conv.w", 8, 8, 3); err != nil {
		return nil, err
	}
	if m.convB, err = add("conv.b", 8); err != nil {
		return nil, err
	}
	if m.gnW, err = add("gn.w", 8); err != nil {
		return nil, err
	}
	if m.gnB, err = add("gn.b", 8); err != nil {
		return nil, err
	}
	if m.outW, err = add("out.w", 4, 8, 1); err != nil {
		return nil, err
	}
	if m.outB, err = add("out.b", 4); err != nil {
		return nil, err
	}
	return m, nil
}

func (m *captureSeqModel) Forward(cont *Tensor) *Tensor {
	bs, length := cont.Shape[0], cont.Shape[1]
	e := EmbeddingFromIndexBuffer(m.emb, m.idsBuf, []int{bs, length}, -1)
	h := Conv1d(Concat(2, e, cont), m.inW, m.inB, 1)
	h = Add(h, GELU(GroupNorm(Conv1d(h, m.convW, m.convB, 1), m.gnW, m.gnB, 2, 1e-5), false))
	return Conv1d(h, m.outW, m.outB, 1)
}

func TestSequenceGraphCaptureCUDA(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, e := NewCUDAContext()
	if e != nil {
		t.Skip(e)
	}
	defer ctx.Close()
	graphModel, e := newCaptureSeqModel(tensor.CUDA)
	if e != nil {
		t.Fatal(e)
	}
	eagerModel, e := newCaptureSeqModel(tensor.CUDA)
	if e != nil {
		t.Fatal(e)
	}
	rng := rand.New(rand.NewSource(405))
	for i, p := range graphModel.params {
		values := make([]float32, p.Value.Numel())
		for j := range values {
			values[j] = float32(rng.NormFloat64() * .03)
		}
		if e := p.Value.CopyFrom(values); e != nil {
			t.Fatal(e)
		}
		if e := eagerModel.params[i].Value.CopyFrom(values); e != nil {
			t.Fatal(e)
		}
	}
	ids := make([]int, 2*5)
	for i := range ids {
		ids[i] = i % 16
	}
	for _, m := range []*captureSeqModel{graphModel, eagerModel} {
		buf, err := NewIndexBuffer(ids)
		if err != nil {
			t.Fatal(err)
		}
		m.idsBuf = buf
		defer buf.Close()
	}
	cont, e := New(make([]float32, 2*5*4), []int{2, 5, 4}, tensor.CUDA, false)
	if e != nil {
		t.Fatal(e)
	}
	defer cont.Close()
	target, e := New(make([]float32, 2*5*4), []int{2, 5, 4}, tensor.CUDA, false)
	if e != nil {
		t.Fatal(e)
	}
	defer target.Close()
	graphOpt := NewAdamW(graphModel.params, .001, .01)
	eagerOpt := NewAdamW(eagerModel.params, .001, .01)
	step := func(m *captureSeqModel, opt *AdamW) error {
		opt.ZeroGrad()
		loss := L1Loss(m.Forward(cont), target, LossOptions{})
		if e := loss.Backward(); e != nil {
			return e
		}
		ClipGradNorm(m.params, 1)
		opt.Step()
		loss.ReleaseGraph()
		return nil
	}
	if e := step(graphModel, graphOpt); e != nil {
		t.Fatal(e)
	}
	if e := step(eagerModel, eagerOpt); e != nil {
		t.Fatal(e)
	}
	if e := graphOpt.PrepareGraph(); e != nil {
		t.Fatal(e)
	}
	stream, e := cuda.NewStream()
	if e != nil {
		t.Fatal(e)
	}
	defer stream.Destroy()
	if e := SetBLASStream(stream); e != nil {
		t.Fatal(e)
	}
	graph, e := cuda.Capture(stream, func() error { return step(graphModel, graphOpt) })
	if e != nil {
		t.Fatal(e)
	}
	defer graph.Close()
	for i := 0; i < 2; i++ {
		if e := graph.Launch(); e != nil {
			t.Fatal(e)
		}
	}
	if e := stream.Synchronize(); e != nil {
		t.Fatal(e)
	}
	if e := SetBLASStream(nil); e != nil {
		t.Fatal(e)
	}
	count, e := graphOpt.GraphStepCount()
	if e != nil {
		t.Fatal(e)
	}
	if count != 3 {
		t.Fatalf("device optimizer step %d, want 3", count)
	}
	state, e := graphOpt.State()
	if e != nil {
		t.Fatal(e)
	}
	if state.StepCount != count {
		t.Fatalf("checkpoint used stale host step %d, want %d", state.StepCount, count)
	}
	for i := 0; i < 2; i++ {
		if e := step(eagerModel, eagerOpt); e != nil {
			t.Fatal(e)
		}
	}
	for i, p := range graphModel.params {
		got, e := p.Value.ToHost()
		if e != nil {
			t.Fatal(e)
		}
		want, e := eagerModel.params[i].Value.ToHost()
		if e != nil {
			t.Fatal(e)
		}
		for j := range got {
			if math.Abs(float64(got[j]-want[j])) > 2e-4 {
				t.Fatalf("%s[%d] graph %g eager %g", p.Name, j, got[j], want[j])
			}
		}
	}
}
