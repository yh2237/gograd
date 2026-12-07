package autograd

import (
	"fmt"
	"math/rand"

	"github.com/yh2237/gograd/tensor"
)

// KVCache stores past key and value tensors shaped [batch, numKVHeads, seq, headDim]
// for incremental autoregressive decoding.
type KVCache struct {
	K, V *Tensor
}

func (c *KVCache) SeqLen() int {
	if c == nil || c.K == nil {
		return 0
	}
	return c.K.Shape[2]
}

func (c *KVCache) Close() {
	if c == nil {
		return
	}
	if c.K != nil {
		c.K.Close()
		c.K = nil
	}
	if c.V != nil {
		c.V.Close()
		c.V = nil
	}
}

func (c *KVCache) Reset() { c.Close() }

func (c *KVCache) Append(k, v *Tensor) (*Tensor, *Tensor) {
	if c.K == nil {
		c.K = k.Detach()
		c.V = v.Detach()
		return c.K, c.V
	}
	var nextK, nextV *Tensor
	NoGrad(func() {
		nextK = Concat(2, c.K, k)
		nextV = Concat(2, c.V, v)
	})
	oldK, oldV := c.K, c.V
	c.K, c.V = nextK.Detach(), nextV.Detach()
	nextK.Close()
	nextV.Close()
	oldK.Close()
	oldV.Close()
	return c.K, c.V
}

// GroupedQueryAttention implements Multi-Head, Grouped-Query, and Multi-Query
// Attention with optional RoPE and KV-cache decoding.
type GroupedQueryAttention struct {
	Module
	ModelDim   int
	NumHeads   int
	NumKVHeads int
	HeadDim    int
	UseRoPE    bool
	RoPETheta  float64
	QProj      *LinearLayer
	KProj      *LinearLayer
	VProj      *LinearLayer
	OutProj    *LinearLayer
}

func NewGroupedQueryAttention(modelDim, numHeads, numKVHeads int, device tensor.Device) (*GroupedQueryAttention, error) {
	if modelDim <= 0 || numHeads <= 0 || numKVHeads <= 0 || modelDim%numHeads != 0 || numHeads%numKVHeads != 0 {
		return nil, fmt.Errorf("autograd: invalid GroupedQueryAttention dims model=%d heads=%d kvHeads=%d", modelDim, numHeads, numKVHeads)
	}
	headDim := modelDim / numHeads
	kvDim := numKVHeads * headDim
	rng := rand.New(rand.NewSource(1))
	qProj, err := NewLinearLayer(modelDim, modelDim, device, rng)
	if err != nil {
		return nil, err
	}
	kProj, err := NewLinearLayer(modelDim, kvDim, device, rng)
	if err != nil {
		return nil, err
	}
	vProj, err := NewLinearLayer(modelDim, kvDim, device, rng)
	if err != nil {
		return nil, err
	}
	outProj, err := NewLinearLayer(modelDim, modelDim, device, rng)
	if err != nil {
		return nil, err
	}
	g := &GroupedQueryAttention{
		ModelDim:   modelDim,
		NumHeads:   numHeads,
		NumKVHeads: numKVHeads,
		HeadDim:    headDim,
		RoPETheta:  10000,
		QProj:      qProj,
		KProj:      kProj,
		VProj:      vProj,
		OutProj:    outProj,
	}
	g.Children = []NamedModule{
		{Name: "q_proj", Module: &qProj.Module},
		{Name: "k_proj", Module: &kProj.Module},
		{Name: "v_proj", Module: &vProj.Module},
		{Name: "out_proj", Module: &outProj.Module},
	}
	return g, nil
}

func (g *GroupedQueryAttention) Forward(x, mask *Tensor, cache *KVCache) *Tensor {
	if len(x.Shape) != 3 || x.Shape[2] != g.ModelDim {
		panic("autograd: GroupedQueryAttention expects [batch, seq, modelDim]")
	}
	batch, seq := x.Shape[0], x.Shape[1]
	offset := cache.SeqLen()

	q := Transpose(Reshape(g.QProj.Forward(x), batch, seq, g.NumHeads, g.HeadDim), 1, 2)
	k := Transpose(Reshape(g.KProj.Forward(x), batch, seq, g.NumKVHeads, g.HeadDim), 1, 2)
	v := Transpose(Reshape(g.VProj.Forward(x), batch, seq, g.NumKVHeads, g.HeadDim), 1, 2)

	if g.UseRoPE {
		theta := g.RoPETheta
		if theta <= 0 {
			theta = 10000
		}
		q = RotaryHalfWithOffset(q, theta, offset)
		k = RotaryHalfWithOffset(k, theta, offset)
	}
	if cache != nil {
		k, v = cache.Append(k, v)
	}
	kvSeq := k.Shape[2]
	if g.NumKVHeads < g.NumHeads {
		rep := g.NumHeads / g.NumKVHeads
		k = Reshape(Expand(Reshape(k, batch, g.NumKVHeads, 1, kvSeq, g.HeadDim), batch, g.NumKVHeads, rep, kvSeq, g.HeadDim), batch, g.NumHeads, kvSeq, g.HeadDim)
		v = Reshape(Expand(Reshape(v, batch, g.NumKVHeads, 1, kvSeq, g.HeadDim), batch, g.NumKVHeads, rep, kvSeq, g.HeadDim), batch, g.NumHeads, kvSeq, g.HeadDim)
	}
	attn := ScaledDotProductAttention(q, k, v, mask)
	merged := Reshape(Transpose(attn, 1, 2).Contiguous(), batch, seq, g.ModelDim)
	return g.OutProj.Forward(merged)
}
