package autograd

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

type varLenConvModel struct {
	mod    Module
	emb    *EmbeddingLayer
	in     *Conv1dLayer
	blocks []*Conv1dLayer
	norms  []*LayerNormLayer
	out    *Conv1dLayer
}

func newVarLenConvModel(device tensor.Device, seed int64) (*varLenConvModel, error) {
	rng := rand.New(rand.NewSource(seed))
	m := &varLenConvModel{}
	var err error
	if m.emb, err = NewEmbeddingLayer(32, 16, -1, device, rng); err != nil {
		return nil, err
	}
	if m.in, err = NewConv1dLayer(20, 64, 1, 1, device, rng); err != nil {
		return nil, err
	}
	m.mod.Children = append(m.mod.Children,
		NamedModule{"emb", m.emb.StateModule()},
		NamedModule{"in", m.in.StateModule()},
	)
	for i, d := range []int{1, 2, 4} {
		b, err := NewConv1dLayer(64, 64, 3, d, device, rng)
		if err != nil {
			return nil, err
		}
		n, err := NewLayerNormLayer(64, 1e-5, device)
		if err != nil {
			return nil, err
		}
		m.blocks = append(m.blocks, b)
		m.norms = append(m.norms, n)
		m.mod.Children = append(m.mod.Children,
			NamedModule{fmt.Sprintf("b%d", i), b.StateModule()},
			NamedModule{fmt.Sprintf("n%d", i), n.StateModule()},
		)
	}
	if m.out, err = NewConv1dLayer(64, 16, 1, 1, device, rng); err != nil {
		return nil, err
	}
	m.mod.Children = append(m.mod.Children, NamedModule{"out", m.out.StateModule()})
	return m, nil
}

func (m *varLenConvModel) Forward(ids []int, cont *Tensor, seed uint32) *Tensor {
	bs, length := cont.Shape[0], cont.Shape[1]
	h := m.in.Forward(Concat(2, m.emb.Forward(ids, []int{bs, length}), cont))
	for i := range m.blocks {
		r := Dropout(GELU(m.norms[i].Forward(m.blocks[i].Forward(h)), false), .1, seed+uint32(i), true)
		h = Add(h, r)
	}
	return m.out.Forward(h)
}

func TestVariableLengthCUDAMemory(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, e := NewCUDAContext()
	if e != nil {
		t.Fatal(e)
	}
	defer ctx.Close()
	if e = cuda.ReleasePool(); e != nil {
		t.Fatal(e)
	}
	m, e := newVarLenConvModel(tensor.CUDA, 17)
	if e != nil {
		t.Fatal(e)
	}
	params := m.mod.NamedParameters()
	opt := NewAdamW(params, .001, .0001)
	base := cuda.MemoryStats()
	cuda.ResetAllocationPeak()
	runStep := func(step int) cuda.AllocationStats {
		length := 64 + (step*37)%180
		ids := make([]int, 4*length)
		for i := range ids {
			ids[i] = (i + step) % 32
		}
		cont, e := Zeros([]int{4, length, 4}, tensor.CUDA, false)
		if e != nil {
			t.Fatal(e)
		}
		target, e := Zeros([]int{4, length, 16}, tensor.CUDA, false)
		if e != nil {
			t.Fatal(e)
		}
		opt.ZeroGrad()
		loss := L1Loss(m.Forward(ids, cont, uint32(step*8)), target, LossOptions{})
		if e = loss.Backward(); e != nil {
			t.Fatal(e)
		}
		ClipGradNorm(params, 1)
		opt.Step()
		loss.ReleaseGraph()
		cont.Close()
		target.Close()
		s := cuda.MemoryStats()
		if s.CachedBytes > s.CacheLimitBytes {
			t.Fatalf("step %d: cached %d exceeds cap %d", step+1, s.CachedBytes, s.CacheLimitBytes)
		}
		if s.LiveBytes > base.LiveBytes+(4<<20) {
			t.Fatalf("step %d: live bytes grew from %d to %d", step+1, base.LiveBytes, s.LiveBytes)
		}
		return s
	}
	const steps = 16
	for step := 0; step < steps; step++ {
		s := runStep(step)
		if step == 0 || step == steps-1 {
			t.Logf("step=%d live=%d cached=%d reserved=%d peak_reserved=%d", step+1, s.LiveBytes, s.CachedBytes, s.ReservedBytes, s.PeakReservedBytes)
		}
	}
	if e = cuda.Synchronize(); e != nil {
		t.Fatal(e)
	}
	if e = cuda.SetPoolCacheLimit(256 << 20); e != nil {
		t.Fatal(e)
	}
	defer cuda.SetPoolCacheLimit(base.CacheLimitBytes)
	if trimmed := cuda.MemoryStats(); trimmed.CachedBytes > 256<<20 {
		t.Fatalf("trimmed cache %d exceeds 256 MiB", trimmed.CachedBytes)
	}
	for step := steps; step < steps+6; step++ {
		runStep(step)
	}
}
