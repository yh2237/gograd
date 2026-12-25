package autograd

import (
	"fmt"
	"math/rand"

	"github.com/yh2237/gograd/tensor"
)

// KVCache stores past key and value tensors shaped [batch, numKVHeads, seq, headDim]
// for incremental autoregressive decoding.
type KVCache struct {
	K, V           *Tensor
	kStore, vStore *Tensor
}

func (c *KVCache) SeqLen() int {
	if c == nil || c.K == nil {
		return 0
	}
	return c.K.Shape[2]
}

func (c *KVCache) releaseStores() {
	if c.kStore != nil {
		c.kStore.Close()
		c.kStore = nil
	}
	if c.vStore != nil {
		c.vStore.Close()
		c.vStore = nil
	}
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
	c.releaseStores()
}

func (c *KVCache) Reset() { c.Close() }

func canUseCPUKVCache(k, v *Tensor) bool {
	if k.Device != tensor.CPU || v.Device != tensor.CPU || k.RequiresGrad || v.RequiresGrad {
		return false
	}
	if len(k.Shape) != 4 || len(v.Shape) != 4 {
		return false
	}
	for i := range k.Shape {
		if k.Shape[i] != v.Shape[i] {
			return false
		}
	}
	return true
}

func kvCacheStoreMatches(store *Tensor, shape []int) bool {
	s := store.Shape
	return s[0] == shape[0] && s[1] == shape[1] && s[3] == shape[3]
}

func newKVCacheCPUTensor(values []float32, shape []int) *Tensor {
	return &Tensor{
		Data:    values,
		storage: cpuStorage(values, true),
		Shape:   append([]int(nil), shape...),
		Strides: strides(shape),
		DType:   Float32,
		Device:  tensor.CPU,
	}
}

func kvCacheView(store *Tensor, seqLen int) *Tensor {
	b, h, cap, d := store.Shape[0], store.Shape[1], store.Shape[2], store.Shape[3]
	shape := []int{b, h, seqLen, d}
	st := []int{h * cap * d, cap * d, d, 1}
	if b == 1 && h == 1 {
		st = strides(shape)
	}
	if store.Device != tensor.CPU {
		return &Tensor{
			storage:       store.storage.acquire(),
			Shape:         shape,
			Strides:       st,
			DType:         Float32,
			Device:        store.Device,
			buf:           store.buf,
			outputVersion: store.storage.version.Load(),
		}
	}
	data := store.Data
	if b == 1 && h == 1 && seqLen != cap {
		data = data[:seqLen*d]
	}
	return &Tensor{
		Data:    data,
		storage: store.storage.acquire(),
		Shape:   shape,
		Strides: st,
		DType:   Float32,
		Device:  tensor.CPU,
	}
}

func (c *KVCache) appendCPU(k, v *Tensor) (*Tensor, *Tensor) {
	k.assertOpen()
	v.assertOpen()
	kk, vv := k, v
	if !kk.IsContiguous() {
		kk = k.Contiguous()
		defer kk.Close()
	}
	if !vv.IsContiguous() {
		vv = v.Contiguous()
		defer vv.Close()
	}
	b, h, add, d := kk.Shape[0], kk.Shape[1], kk.Shape[2], kk.Shape[3]
	oldSeq := c.SeqLen()
	seqLen := oldSeq + add
	capSeq := 0
	if c.kStore != nil {
		capSeq = c.kStore.Shape[2]
	}
	var oldK, oldV, oldKStore, oldVStore *Tensor
	if c.kStore == nil || seqLen > capSeq {
		if capSeq == 0 {
			capSeq = max(seqLen, 1)
		} else {
			for capSeq < seqLen {
				capSeq *= 2
			}
		}
		n := b * h * capSeq * d
		kBuf := cpuAllocUninit(n)
		vBuf := cpuAllocUninit(n)
		if oldSeq > 0 && c.kStore != nil {
			oldCap := c.kStore.Shape[2]
			for row := 0; row < b*h; row++ {
				src := row * oldCap * d
				dst := row * capSeq * d
				copy(kBuf[dst:dst+oldSeq*d], c.kStore.Data[src:src+oldSeq*d])
				copy(vBuf[dst:dst+oldSeq*d], c.vStore.Data[src:src+oldSeq*d])
			}
		}
		storeShape := []int{b, h, capSeq, d}
		newKStore := newKVCacheCPUTensor(kBuf, storeShape)
		newVStore := newKVCacheCPUTensor(vBuf, storeShape)
		oldK, oldV = c.K, c.V
		oldKStore, oldVStore = c.kStore, c.vStore
		c.kStore, c.vStore = newKStore, newVStore
		c.K, c.V = nil, nil
	}
	capSeq = c.kStore.Shape[2]
	rowLen := add * d
	for row := 0; row < b*h; row++ {
		src := row * rowLen
		dst := (row*capSeq + oldSeq) * d
		copy(c.kStore.Data[dst:dst+rowLen], kk.Data[src:src+rowLen])
		copy(c.vStore.Data[dst:dst+rowLen], vv.Data[src:src+rowLen])
	}
	if oldK != nil {
		oldK.Close()
	}
	if oldV != nil {
		oldV.Close()
	}
	if oldKStore != nil {
		oldKStore.Close()
	}
	if oldVStore != nil {
		oldVStore.Close()
	}
	if c.K != nil {
		c.K.Close()
	}
	if c.V != nil {
		c.V.Close()
	}
	c.K = kvCacheView(c.kStore, seqLen)
	c.V = kvCacheView(c.vStore, seqLen)
	return c.K, c.V
}

func canUseCUDAKVCache(k, v *Tensor) bool {
	if k.Device != tensor.CUDA || v.Device != tensor.CUDA || k.RequiresGrad || v.RequiresGrad {
		return false
	}
	if len(k.Shape) != 4 || len(v.Shape) != 4 {
		return false
	}
	for i := range k.Shape {
		if k.Shape[i] != v.Shape[i] {
			return false
		}
	}
	return true
}

func (c *KVCache) appendCUDA(k, v *Tensor) (*Tensor, *Tensor) {
	k.assertOpen()
	v.assertOpen()
	kk, vv := k, v
	if !kk.IsContiguous() {
		kk = k.Contiguous()
		defer kk.Close()
	}
	if !vv.IsContiguous() {
		vv = v.Contiguous()
		defer vv.Close()
	}
	b, h, add, d := kk.Shape[0], kk.Shape[1], kk.Shape[2], kk.Shape[3]
	oldSeq := c.SeqLen()
	seqLen := oldSeq + add
	capSeq := 0
	if c.kStore != nil {
		capSeq = c.kStore.Shape[2]
	}
	var oldK, oldV, oldKStore, oldVStore *Tensor
	if c.kStore == nil || seqLen > capSeq {
		if capSeq == 0 {
			capSeq = max(16, seqLen)
		} else {
			for capSeq < seqLen {
				capSeq *= 2
			}
		}
		n := b * h * capSeq * d
		kBuf := mustAlloc(n)
		vBuf := mustAlloc(n)
		storeShape := []int{b, h, capSeq, d}
		newKStore := newKVCacheCUDATensor(kBuf, storeShape)
		newVStore := newKVCacheCUDATensor(vBuf, storeShape)
		if oldSeq > 0 && c.kStore != nil {
			oldCap := c.kStore.Shape[2]
			kvCopyStrided(c.kStore.buf, newKStore.buf, b*h*oldSeq*d, oldSeq, oldCap, 0, d, capSeq)
			kvCopyStrided(c.vStore.buf, newVStore.buf, b*h*oldSeq*d, oldSeq, oldCap, 0, d, capSeq)
		}
		oldK, oldV = c.K, c.V
		oldKStore, oldVStore = c.kStore, c.vStore
		c.kStore, c.vStore = newKStore, newVStore
		c.K, c.V = nil, nil
	}
	capSeq = c.kStore.Shape[2]
	kvCopyStrided(kk.buf, c.kStore.buf, b*h*add*d, add, add, oldSeq, d, capSeq)
	kvCopyStrided(vv.buf, c.vStore.buf, b*h*add*d, add, add, oldSeq, d, capSeq)
	if oldK != nil {
		oldK.Close()
	}
	if oldV != nil {
		oldV.Close()
	}
	if oldKStore != nil {
		oldKStore.Close()
	}
	if oldVStore != nil {
		oldVStore.Close()
	}
	if c.K != nil {
		c.K.Close()
	}
	if c.V != nil {
		c.V.Close()
	}
	c.kStore.storage.version.Add(1)
	c.vStore.storage.version.Add(1)
	c.K = kvCacheView(c.kStore, seqLen)
	c.V = kvCacheView(c.vStore, seqLen)
	return c.K, c.V
}

func (c *KVCache) Append(k, v *Tensor) (*Tensor, *Tensor) {
	if c.K == nil {
		if canUseCPUKVCache(k, v) {
			return c.appendCPU(k, v)
		}
		if canUseCUDAKVCache(k, v) {
			return c.appendCUDA(k, v)
		}
		c.K = k.Detach()
		c.V = v.Detach()
		return c.K, c.V
	}
	if c.kStore != nil && c.vStore != nil &&
		kvCacheStoreMatches(c.kStore, k.Shape) && kvCacheStoreMatches(c.vStore, v.Shape) {
		if canUseCPUKVCache(k, v) && c.kStore.Device == tensor.CPU {
			return c.appendCPU(k, v)
		}
		if canUseCUDAKVCache(k, v) && c.kStore.Device == tensor.CUDA {
			return c.appendCUDA(k, v)
		}
	}
	c.releaseStores()
	var nextK, nextV *Tensor
	defer func() {
		if nextK != nil {
			nextK.Close()
		}
		if nextV != nil {
			nextV.Close()
		}
	}()
	NoGrad(func() {
		nextK = Concat(2, c.K, k)
		nextV = Concat(2, c.V, v)
	})
	oldK, oldV := c.K, c.V
	c.K, c.V = nextK.Detach(), nextV.Detach()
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
	closeLinear := func(l *LinearLayer) {
		if l != nil {
			l.Weight.Close()
			l.Bias.Close()
		}
	}
	qProj, err := NewLinearLayer(modelDim, modelDim, device, rng)
	if err != nil {
		return nil, err
	}
	kProj, err := NewLinearLayer(modelDim, kvDim, device, rng)
	if err != nil {
		closeLinear(qProj)
		return nil, err
	}
	vProj, err := NewLinearLayer(modelDim, kvDim, device, rng)
	if err != nil {
		closeLinear(qProj)
		closeLinear(kProj)
		return nil, err
	}
	outProj, err := NewLinearLayer(modelDim, modelDim, device, rng)
	if err != nil {
		closeLinear(qProj)
		closeLinear(kProj)
		closeLinear(vProj)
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
		prevK, prevV := k, v
		k, v = cache.Append(k, v)
		// Projected K/V are consumed by the cache; their detached projections
		// would otherwise stay unreachable from the output graph and leak.
		if prevK != k {
			prevK.ReleaseGraph()
		}
		if prevV != v {
			prevV.ReleaseGraph()
		}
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
